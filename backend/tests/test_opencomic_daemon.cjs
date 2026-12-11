const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {createRequire} = require('node:module');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {checkInstalled} = require('../src/nodes/impl/opencomic/patch-daemon-tta.cjs');
const {modelArguments, NativeHalftones} = require('../src/nodes/impl/opencomic/halftone-vulkan.cjs');
const {combineModels} = require('../src/nodes/impl/opencomic/merge-ncnn.cjs');

const runtime = process.env.CHAINNER_OPENCOMIC_RUNTIME || path.join(__dirname, '../src/nodes/impl/opencomic');
const deps = createRequire(path.resolve(runtime, 'package.json'));

test('TTA starts a distinct network and each mode reuses its loaded daemon', async t => {
    checkInstalled(deps.resolve('opencomic-ai-bin'));
    const AI = deps('opencomic-ai-bin');
    const started = [];
    const submitted = [];
    // Exercise the package's real argument partitioning and key lookup. Only
    // replace the native process so this regression can run without Vulkan.
    t.mock.method(AI, 'daemon', (key, binary, args, model, ready) => {
        started.push(args.slice());
        const daemon = {
            push: page => submitted.push({key, page}),
            close() {},
        };
        AI.daemons.set(key, daemon);
        ready();
        return daemon;
    });
    t.after(() => AI.closeAllDaemons());
    for (const tta of [false, true, true, false]) {
        const args = ['-i', 'page.png', '-o', 'out.png', '-m', 'models', ...(tta ? ['-x'] : []), '-p', '-n', 'model'];
        await AI.spawnDaemon('upscayl', args, {}, {});
    }
    assert.deepEqual(started, [
        ['-m', 'models', '-p', '-n', 'model'],
        ['-m', 'models', '-x', '-p', '-n', 'model'],
    ]);
    assert.equal(submitted[0].key, submitted[3].key);
    assert.equal(submitted[1].key, submitted[2].key);
    assert.notEqual(submitted[0].key, submitted[1].key);
    for (const {page} of submitted) assert.deepEqual(page, ['-i', 'page.png', '-o', 'out.png']);
});

test('a failed mask read waits for in-flight descreening before the worker cleans up', async t => {
    const AI = deps('opencomic-ai-bin');
    const {modelsPath, sharp} = AI;
    t.after(() => Object.assign(AI, {modelsPath, sharp}));
    AI.modelsPath = __dirname;
    t.mock.method(AI, 'getModels', async () => {});
    const mask = 'opencomic-ai-descreen-mask-fast-v4';
    const descreen = 'opencomic-ai-descreen-hard-balanced-v4-preview';
    const events = [];
    t.mock.method(AI, 'image', async (_source, _destination, step) => {
        if (step.model === mask) {
            events.push('mask generated');
            return;
        }
        assert.equal(step.model, descreen);
        events.push('descreen started');
        await new Promise(resolve => setImmediate(resolve));
        events.push('descreen finished');
    });
    AI.sharp = () => {
        events.push('mask read');
        throw new Error('Unreadable mask');
    };
    const steps = [{model: descreen, keepBigHalftone: {model: mask}}];
    await assert.rejects(AI.pipeline('source.png', 'dest.png', steps), /Unreadable mask/u);
    assert.deepEqual(events, ['mask generated', 'descreen started', 'mask read', 'descreen finished']);
});

test('the Vulkan halftone worker uses each selected model and declines unsupported settings', t => {
    const AI = deps('opencomic-ai-bin');
    const {modelsPath} = AI;
    t.after(() => { AI.modelsPath = modelsPath; });
    AI.setModelsPath(__dirname);
    const artifact = {model: 'opencomic-ai-artifact-removal-balanced-v4-preview', tileSize: 512};
    const mask = {model: 'opencomic-ai-descreen-mask-fast-v4', tileSize: 512, minSize: 3};
    const descreen = {model: 'opencomic-ai-descreen-hard-balanced-v4-preview', tileSize: 512, keepBigHalftone: mask};
    const upscale = {model: 'opencomic-ai-upscale-balanced-v3', scale: 2, tileSize: 512};
    const stages = [artifact, mask, descreen, upscale];
    const args = modelArguments(AI, [artifact, descreen, upscale]);
    assert.equal(args.length, 4 * stages.length);
    for (const [i, stage] of stages.entries()) {
        const flags = AI.args(stage);
        assert.equal(args[i * 4], path.join(flags[flags.indexOf('-m') + 1], flags[flags.indexOf('-n') + 1]));
        assert.equal(args[i * 4 + 1], '512');
        assert.equal(args[i * 4 + 3], String(stage.scale || 1));
    }
    assert.equal(modelArguments(AI, [descreen, upscale]), null);
    assert.equal(modelArguments(AI, [artifact, {...descreen, keepBigHalftone: null}, upscale]), null);
    assert.equal(modelArguments(AI, [artifact, {...descreen, keepBigHalftone: {...mask, artifactRemoval: artifact}}, upscale]), null);
    assert.equal(modelArguments(AI, [{...artifact, fp32: true}, descreen, upscale]), null);
    assert.equal(modelArguments(AI, [artifact, descreen, {...upscale, tta: true}]), null);
    assert.equal(modelArguments(AI, [artifact, descreen, {...upscale, model: 'local-custom'}]), null);
});

test('Vulkan selects the same pixels as the whole-page CPU mask', {
    skip: process.platform !== 'win32' || !process.env.CHAINNER_OPENCOMIC_GPU_TEST,
}, async t => {
    const AI = deps('opencomic-ai-bin');
    const sharp = deps('sharp');
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'opencomic-mask-test-'));
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    // Identity networks pass the synthetic green-channel prediction through.
    // A black descreen output makes the restored red channel exactly the selection mask.
    for (const [name, layer] of [['identity', 'ReLU'], ['black', 'Clip']]) {
        const params = '7767517\n2 2\nInput input 0 1 in0\n' +
            layer + ' result 1 1 in0 out0' + (name === 'black' ? ' 0=0 1=0' : '') + '\n';
        await fs.writeFile(path.join(root, name + '.param'), params);
        await fs.writeFile(path.join(root, name + '.bin'), '');
    }
    const helper = new NativeHalftones({
        sharp, daemonIdleTimeout: 60000, closeAllDaemons() {},
        model: name => ({type: name.slice('opencomic-ai-'.length), upscaler: 'upscayl'}),
        args: step => ['-m', root, '-n', step.model === 'opencomic-ai-descreen' ? 'black' : 'identity',
            '-t', '64', '-z', '1'],
    }, runtime);
    try {
        // Reuse one worker across page sizes and thresholds. No CPU selection
        // method is provided, so falling back cannot accidentally pass this test.
        const cases = [
            {w: 50, h: 1, minPixels: 50, selected: 50},
            {w: 50, h: 1, minPixels: 51, selected: 0},
            {w: 2, h: 95, minPixels: 4},
            {w: 173, h: 97, minPixels: 50, minSize: 3.25},
            {w: 173, h: 97, minPixels: 50, minSize: 100},
        ];
        function toneAt(w, x, y) {
            if (w === 50) return 128;
            if (w === 2) return Math.floor(y / 2) % 4 === x ? 255 : 100;
            if (x % 39 < 3 || y % 37 < 3) return 77;
            return (Math.floor(x / 32) + Math.floor(y / 32)) % 2 ? 180 : 255;
        }
        for (const {w, h, minPixels, minSize = 0, selected} of cases) {
            const prediction = Buffer.alloc(w * h), rgb = Buffer.alloc(3 * w * h);
            for (let i = 0; i < prediction.length; i++) {
                const x = i % w, y = Math.floor(i / w);
                prediction[i] = toneAt(w, x, y);
                rgb[i * 3 + 1] = prediction[i];
                rgb[i * 3] = 255;
            }
            const source = path.join(root, 'input.png'), dest = path.join(root, 'out.png');
            await sharp(rgb, {raw: {width: w, height: h, channels: 3}}).png().toFile(source);
            const mask = {model: 'opencomic-ai-descreen-mask', minSize, minPixels};
            const steps = [{model: 'opencomic-ai-artifact-removal'},
                {model: 'opencomic-ai-descreen', keepBigHalftone: mask}, {model: 'opencomic-ai-upscale'}];
            const expected = await AI.halftoneSelection(prediction, w, h, mask);
            if (selected !== undefined) assert.equal(expected.filter(Boolean).length, selected);
            assert.equal(await helper.render(source, dest, steps, root, () => {}), true);
            const actual = await sharp(dest).extractChannel(0).raw().toBuffer();
            assert.deepEqual(actual, expected);
        }
    } finally {
        await helper.close();
    }
});

test('nested Vulkan channel slices preserve offsets, sibling contents and RGB byte order', {
    skip: process.platform !== 'win32' || !process.env.CHAINNER_OPENCOMIC_GPU_TEST,
}, async t => {
    const sharp = deps('sharp');
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'opencomic-slice-test-'));
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    const identity = '7767517\n2 2\nInput input 0 1 in0\nReLU pass 1 1 in0 out0\n';
    const slices = [
        '7767517', '8 15', 'Input input 0 1 in0',
        'Split copies 1 4 in0 a b c d',
        'Concat repeat 4 1 a b c d joined',
        'Slice split 1 2 joined first tail -23300=2,4,8',
        'Slice nested 1 2 tail middle last -23300=2,4,4',
        'Clip clear 1 1 middle cleared 0=0 1=0',
        'Concat join 3 1 first cleared last result',
        'Slice unpack 1 3 result unused out0 rest -23300=3,7,3,2',
    ].join('\n') + '\n';
    for (const [name, params] of [['identity', identity], ['slices', slices]]) {
        await fs.writeFile(path.join(root, name + '.param'), params);
        await fs.writeFile(path.join(root, name + '.bin'), '');
    }
    const helper = new NativeHalftones({
        sharp, daemonIdleTimeout: 60000, closeAllDaemons() {},
        model: name => ({type: name.slice('opencomic-ai-'.length), upscaler: 'upscayl'}),
        args: step => ['-m', root, '-n', step.model === 'opencomic-ai-upscale' ? 'slices' : 'identity',
            '-t', '64', '-z', '1'],
    }, runtime);
    const steps = [{model: 'opencomic-ai-artifact-removal'},
        {model: 'opencomic-ai-descreen', keepBigHalftone: {model: 'opencomic-ai-descreen-mask'}},
        {model: 'opencomic-ai-upscale'}];
    try {
        for (const [width, height] of [[64, 64], [147, 101], [1, 1]]) {
            const rgb = Buffer.alloc(width * height * 3), expected = Buffer.alloc(rgb.length);
            for (let i = 0; i < rgb.length; i += 3) {
                rgb[i] = i % 251;
                rgb[i+1] = (i + 47) % 253;
                rgb[i+2] = (i + 193) % 255;
                // Channels 7..9 of [RGBR, 0000, BRGB].
                expected[i+1] = rgb[i+2];
                expected[i+2] = rgb[i];
            }
            const source = path.join(root, 'in.png'), dest = path.join(root, 'out.png');
            await sharp(rgb, {raw: {width, height, channels: 3}}).png().toFile(source);
            assert.equal(await helper.render(source, dest, steps, root, () => {}), true);
            const output = await sharp(dest).raw().toBuffer();
            assert.deepEqual(output, expected);
        }
    } finally {
        await helper.close();
    }
});

test('a zero-padded Vulkan convolution matches an explicit border on small and ragged tiles', {
    skip: process.platform !== 'win32' || !process.env.CHAINNER_OPENCOMIC_GPU_TEST,
}, async t => {
    const sharp = deps('sharp');
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'opencomic-padding-test-'));
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    await fs.writeFile(path.join(root, 'identity.param'), '7767517\n2 2\nInput input 0 1 in0\nReLU pass 1 1 in0 out0\n');
    await fs.writeFile(path.join(root, 'identity.bin'), '');
    const channels = 24, weightCount = channels * channels * 9;
    const weights = Buffer.alloc(4 + weightCount * 4); // NCNN float32 type tag followed by OIHW weights
    for (let out = 0; out < channels; ++out) {
        for (const [delta, tap, value] of [[0, 4, 0.5], [1, 1, 0.25], [2, 5, 0.125], [0, 8, 0.125]]) {
            const index = (out * channels + (out + delta) % channels) * 9 + tap;
            weights.writeFloatLE(value, 4 + index * 4);
        }
    }
    const steps = [{model: 'opencomic-ai-artifact-removal'},
        {model: 'opencomic-ai-descreen', keepBigHalftone: {model: 'opencomic-ai-descreen-mask'}},
        {model: 'opencomic-ai-upscale'}];
    const inputs = [];
    for (const [width, height] of [[15, 16], [23, 24], [37, 67], [129, 91]]) {
        const data = Buffer.alloc(3 * width * height);
        for (let i = 0; i < data.length; ++i) data[i] = (i * 47 + (i >>> 4)) % 251;
        const file = path.join(root, `input-${width}x${height}.png`);
        await sharp(data, {raw: {width, height, channels: 3}}).png().toFile(file);
        inputs.push(file);
    }
    const reference = new Map();
    for (const model of ['explicit', 'implicit']) {
        const explicit = model === 'explicit';
        const layers = ['Input input 0 1 in0', 'Split copies 1 8 in0 a b c d e f g h',
            'Concat join 8 1 a b c d e f g h joined'];
        if (explicit) layers.push('Padding border 1 1 joined padded 0=1 1=1 2=1 3=1');
        layers.push(`Convolution spatial 1 1 ${explicit ? 'padded' : 'joined'} conv 0=${channels} 1=3 4=${explicit ? 0 : 1} 6=${weightCount}`,
            'Slice rgb 1 2 conv out0 remainder -23300=2,3,21');
        await fs.writeFile(path.join(root, model + '.param'),
            ['7767517', `${layers.length} ${explicit ? 14 : 13}`, ...layers, ''].join('\n'));
        await fs.writeFile(path.join(root, model + '.bin'), weights);
        const helper = new NativeHalftones({
            sharp, daemonIdleTimeout: 60000, closeAllDaemons() {},
            model: name => ({type: name.slice('opencomic-ai-'.length), upscaler: 'upscayl'}),
            args: step => ['-m', root, '-n', step.model === 'opencomic-ai-upscale' ? model : 'identity',
                '-t', '64', '-z', '1'],
        }, runtime);
        try {
            for (const file of inputs) {
                const dest = path.join(root, 'out.png');
                assert.equal(await helper.render(file, dest, steps, root, () => {}), true);
                const rgb = await sharp(dest).raw().toBuffer();
                if (explicit) reference.set(file, rgb);
                else assert.deepEqual(rgb, reference.get(file));
            }
        } finally {
            await helper.close();
        }
    }
});

test('Winograd windows preserve a 96-to-64 convolution across a partial final window', {
    skip: process.platform !== 'win32' || !process.env.CHAINNER_OPENCOMIC_GPU_TEST,
}, async t => {
    const sharp = deps('sharp');
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'opencomic-winograd-window-test-'));
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    await fs.writeFile(path.join(root, 'identity.param'), '7767517\n2 2\nInput input 0 1 in0\nReLU pass 1 1 in0 out0\n');
    await fs.writeFile(path.join(root, 'identity.bin'), '');

    const inputChannels = 96, outputChannels = 64;
    const expansion = Buffer.alloc(4 + inputChannels * 3 * 4);
    for (let i = 0; i < inputChannels * 3; ++i)
        expansion.writeFloatLE((i % 13 - 4) / 8, 4 + i * 4);
    const weightCount = inputChannels * outputChannels * 9;
    const convolution = Buffer.alloc(4 + (weightCount + outputChannels) * 4);
    for (let out = 0; out < outputChannels; ++out) {
        for (const [offset, tap, weight] of [[0, 4, 0.5], [17, 0, 0.125], [11, 8, -0.25], [25, 2, 0.125]]) {
            const index = (out * inputChannels + (out + offset) % inputChannels) * 9 + tap;
            convolution.writeFloatLE(weight, 4 + index * 4);
        }
        convolution.writeFloatLE((out % 9 - 3) / 16, 4 + (weightCount + out) * 4);
    }
    for (const explicit of [true, false]) {
        const name = explicit ? 'full' : 'windowed';
        const layers = ['Input input 0 1 in0',
            'Convolution expand 1 1 in0 expanded 0=96 1=1 6=288'];
        if (explicit) layers.push('Padding border 1 1 expanded padded 0=1 1=1 2=1 3=1');
        layers.push(
            'Convolution spatial 1 1 ' + (explicit ? 'padded' : 'expanded') +
                ' result 0=64 1=3 4=' + (explicit ? '0' : '1') + ' 5=1 6=' + weightCount + ' 9=5',
            'Slice rgb 1 2 result out0 discarded -23300=2,3,61');
        await fs.writeFile(path.join(root, name + '.param'),
            ['7767517', layers.length + ' ' + (layers.length + 1), ...layers, ''].join('\n'));
        await fs.writeFile(path.join(root, name + '.bin'), Buffer.concat([expansion, convolution]));
    }
    const helper = new NativeHalftones({
        sharp, daemonIdleTimeout: 60000, closeAllDaemons() {},
        model: name => ({type: name.slice('opencomic-ai-'.length).split(':')[0], upscaler: 'upscayl'}),
        args: step => ['-m', root, '-n', step.model.split(':')[1] || 'identity', '-t', '512', '-z', '1'],
    }, runtime);
    try {
        const width = 417, height = 279;
        const pixels = Buffer.alloc(width * height * 3);
        for (let i = 0; i < pixels.length; ++i) pixels[i] = (i * 47 + (i >>> 4)) % 251;
        const source = path.join(root, 'input.png');
        await sharp(pixels, {raw: {width, height, channels: 3}}).png().toFile(source);
        const results = [];
        for (const name of ['full', 'windowed']) {
            const steps = [{model: 'opencomic-ai-artifact-removal'},
                {model: 'opencomic-ai-descreen', keepBigHalftone: {model: 'opencomic-ai-descreen-mask'}},
                {model: 'opencomic-ai-upscale:' + name}];
            const dest = path.join(root, name + '.png');
            assert.equal(await helper.render(source, dest, steps, root, () => {}), true);
            results.push(await sharp(dest).raw().toBuffer());
        }
        assert.ok(results[0].equals(results[1]));
    } finally {
        await helper.close();
    }
});

test('the Vulkan gate preserves long depthwise convolutions with explicit zero padding', {
    skip: process.platform !== 'win32' || !process.env.CHAINNER_OPENCOMIC_GPU_TEST,
}, async t => {
    const sharp = deps('sharp');
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'opencomic-depthwise-test-'));
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    await fs.writeFile(path.join(root, 'identity.param'), '7767517\n2 2\nInput input 0 1 in0\nReLU pass 1 1 in0 out0\n');
    await fs.writeFile(path.join(root, 'identity.bin'), '');

    const expansion = Buffer.alloc(4 + 56 * 3 * 4);
    for (let c = 0; c < 56; ++c) expansion.writeFloatLE(1, 4 + (c * 3 + c % 3) * 4);
    const depthwise = [0, 1].map(direction => {
        const data = Buffer.alloc(4 + 8 * 12 * 4);
        for (let c = 0; c < 8; ++c) {
            for (let tap = 0; tap < 11; ++tap)
                data.writeFloatLE(tap === 5 ? 0.5 : ((tap + direction + c) % 7 - 3) / 32,
                    4 + (c * 11 + tap) * 4);
            data.writeFloatLE((c + direction + 1) / 64, 4 + (88 + c) * 4);
        }
        return data;
    });
    const projection = Buffer.alloc(4 + 3 * 28 * 4);
    for (let c = 0; c < 3; ++c) {
        for (const index of [c, 12 + c, 20 + c])
            projection.writeFloatLE(0.5, 4 + (c * 28 + index) * 4);
    }
    for (const explicit of [true, false]) {
        const name = explicit ? 'explicit' : 'fused';
        const layers = ['Input input 0 1 in0',
            'Convolution expand 1 1 in0 expanded 0=56 1=1 6=168',
            'Slice partition 1 3 expanded lhs head branches -23300=3,28,4,24',
            'Slice divide 1 4 branches first second sourceX sourceY -23300=4,4,4,8,8'];
        if (explicit) layers.push('Padding padX 1 1 sourceX paddedX 2=5 3=5');
        layers.push('ConvolutionDepthWise horizontal 1 1 ' + (explicit ? 'paddedX' : 'sourceX') +
            ' filteredX 0=8 1=11 11=1 5=1 6=88 7=8' + (explicit ? '' : ' 4=5 14=0'));
        if (explicit) layers.push('Padding padY 1 1 sourceY paddedY 0=5 1=5');
        layers.push('ConvolutionDepthWise vertical 1 1 ' + (explicit ? 'paddedY' : 'sourceY') +
            ' filteredY 0=8 1=1 11=11 5=1 6=88 7=8' + (explicit ? '' : ' 14=5'),
        'Concat inner 4 1 first second filteredX filteredY tail',
        'Concat outer 2 1 head tail rhs',
        'Mish activate 1 1 lhs activated',
        'BinaryOp gate 2 1 activated rhs gated 0=2',
        'Convolution rgb 1 1 gated out0 0=3 1=1 6=84');
        const blobs = layers.reduce((sum, line) => sum + Number(line.split(' ')[3]), 0);
        await fs.writeFile(path.join(root, name + '.param'),
            ['7767517', layers.length + ' ' + blobs, ...layers, ''].join('\n'));
        await fs.writeFile(path.join(root, name + '.bin'), Buffer.concat([expansion, ...depthwise, projection]));
    }

    const helper = new NativeHalftones({
        sharp, daemonIdleTimeout: 60000, closeAllDaemons() {},
        model: name => ({type: name.slice('opencomic-ai-'.length).split(':')[0], upscaler: 'upscayl'}),
        args: step => ['-m', root, '-n', step.model.split(':')[1] || 'identity', '-t', '512', '-z', '1'],
    }, runtime);
    try {
        for (const [width, height] of [[519, 13], [3, 7]]) {
            const pixels = Buffer.alloc(width * height * 3);
            for (let i = 0; i < pixels.length; ++i) pixels[i] = (i * 47 + (i >>> 4)) % 251;
            const source = path.join(root, 'input.png');
            await sharp(pixels, {raw: {width, height, channels: 3}}).png().toFile(source);
            const results = [];
            for (const name of ['explicit', 'fused']) {
                const steps = [{model: 'opencomic-ai-artifact-removal'},
                    {model: 'opencomic-ai-descreen', keepBigHalftone: {model: 'opencomic-ai-descreen-mask'}},
                    {model: 'opencomic-ai-upscale:' + name}];
                const dest = path.join(root, name + '.png');
                assert.equal(await helper.render(source, dest, steps, root, () => {}), true);
                results.push(await sharp(dest).raw().toBuffer());
            }
            assert.equal(results[0].length, width * height * 3);
            assert.ok(results[0].some(value => value !== results[0][0]));
            assert.ok(results[0].equals(results[1]), `depthwise pixels differ at ${width} × ${height}`);
        }
    } finally {
        await helper.close();
    }
});

test('the Vulkan merged graph preserves the legacy RGB output on ragged tiles', {
    skip: process.platform !== 'win32' || !process.env.CHAINNER_OPENCOMIC_COMBINED_GPU_TEST,
}, async t => {
    const AI = deps('opencomic-ai-bin');
    const sharp = deps('sharp');
    const {modelsPath, sharp: originalSharp} = AI;
    const installedModels = process.env.CHAINNER_OPENCOMIC_MODELS;
    assert.ok(installedModels, 'Set CHAINNER_OPENCOMIC_MODELS to the installed OpenComic weights');
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'opencomic-merged-test-'));
    const models = path.join(root, 'models');
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    await fs.mkdir(models);
    AI.setModelsPath(installedModels);
    AI.setSharp(sharp);
    const native = new NativeHalftones(AI, runtime);
    const steps = [
        {model: 'opencomic-ai-artifact-removal-balanced-v4-preview', tileSize: 64},
        {model: 'opencomic-ai-descreen-hard-balanced-v4-preview', tileSize: 64},
        {model: 'opencomic-ai-upscale-balanced-v3', scale: 2, tileSize: 64},
    ];
    try {
        const pipeline = combineModels(AI, steps, models);
        const fixtures = [];
        for (const [width, height] of [[31, 47], [139, 109]]) {
            const source = path.join(root, `source-${width}.png`);
            const dest = path.join(root, `reference-${width}.png`);
            const pixels = Buffer.alloc(width * height * 3);
            for (let i = 0; i < pixels.length; ++i) pixels[i] = (i * 47 + (i >>> 4)) % 251;
            await sharp(pixels, {raw: {width, height, channels: 3}}).png().toFile(source);
            await AI.pipeline(source, dest, pipeline);
            fixtures.push({source, dest, width, height});
        }
        for (const {source, dest, width, height} of fixtures) {
            const output = path.join(root, `output-${width}.png`);
            assert.equal(await native.render(source, output, pipeline, models, () => {}, true), true);
            const actual = await sharp(output).raw().toBuffer({resolveWithObject: true});
            assert.deepEqual([actual.info.width, actual.info.height], [width * 2, height * 2]);
            assert.deepEqual(actual.data, await sharp(dest).raw().toBuffer());
        }
    } finally {
        await native.close();
        AI.closeAllDaemons();
        Object.assign(AI, {modelsPath, sharp: originalSharp});
    }
});

test('Vulkan channel normalization matches the two permutations and LayerNorm', {
    skip: process.platform !== 'win32' || !process.env.CHAINNER_OPENCOMIC_GPU_TEST,
}, async t => {
    const sharp = deps('sharp');
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'opencomic-norm-test-'));
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    await fs.writeFile(path.join(root, 'identity.param'), '7767517\n2 2\nInput input 0 1 in0\nReLU pass 1 1 in0 out0\n');
    await fs.writeFile(path.join(root, 'identity.bin'), '');
    const channels = 64;
    const weights = Buffer.alloc(4 + channels * 6 * 4);
    let offset = 4; // The NCNN float32 storage tag precedes the convolution weights.
    for (let c = 0; c < channels; ++c)
        for (let component = 0; component < 3; ++component, offset += 4)
            weights.writeFloatLE(((c * (component + 7)) % 23 - 11) / 16, offset);
    for (let c = 0; c < channels; ++c, offset += 4)
        weights.writeFloatLE((c % 11 - 5) / 16, offset);
    for (let c = 0; c < channels; ++c, offset += 4)
        weights.writeFloatLE(0.5 + (c % 13) / 16, offset);
    for (let c = 0; c < channels; ++c, offset += 4)
        weights.writeFloatLE((c % 5 - 2) / 16, offset);
    for (const name of ['separate', 'fused']) {
        const layers = [
            'Input input 0 1 in0',
            'Convolution expand 1 1 in0 features 0=64 1=1 5=1 6=192',
            'Permute channels_last 1 1 features reordered 0=3',
            'LayerNorm normalize 1 1 reordered normalized 0=64 1=1e-6',
            'Permute channels_first 1 1 normalized packed 0=4',
            'Slice rgb 1 2 packed rgb unneeded -23300=2,3,61',
            'BinaryOp scale 1 1 rgb scaled 0=2 1=1 2=0.25',
            'BinaryOp offset 1 1 scaled out0 0=0 1=1 2=0.5',
        ];
        // A second consumer prevents fusion while the requested output stays the same.
        if (name === 'separate') layers.splice(4, 0, 'ReLU extra_consumer 1 1 normalized other');
        await fs.writeFile(path.join(root, name + '.param'),
            ['7767517', (layers.length + ' ' + (layers.length + 1)), ...layers, ''].join('\n'));
        await fs.writeFile(path.join(root, name + '.bin'), weights);
    }
    const helper = new NativeHalftones({
        sharp, daemonIdleTimeout: 60000, closeAllDaemons() {},
        model: name => ({type: name.slice('opencomic-ai-'.length).split(':')[0], upscaler: 'upscayl'}),
        args: step => ['-m', root, '-n', step.model.split(':')[1] || 'identity', '-t', '64', '-z', '1'],
    }, runtime);
    try {
        for (const [width, height] of [[64, 64], [143, 95]]) {
            const rgb = Buffer.alloc(width * height * 3);
            for (let i = 0; i < rgb.length; ++i) rgb[i] = (i * 109 + (i >>> 5)) % 256;
            const source = path.join(root, 'input.png');
            await sharp(rgb, {raw: {width, height, channels: 3}}).png().toFile(source);
            const results = [];
            for (const name of ['separate', 'fused']) {
                const steps = [{model: 'opencomic-ai-artifact-removal'},
                    {model: 'opencomic-ai-descreen', keepBigHalftone: {model: 'opencomic-ai-descreen-mask'}},
                    {model: 'opencomic-ai-upscale:' + name}];
                const dest = path.join(root, name + '.png');
                assert.equal(await helper.render(source, dest, steps, root, () => {}), true);
                results.push(await sharp(dest).raw().toBuffer());
            }
            assert.ok(results[0].equals(results[1]), 'RGB differs after normalizing ' + width + 'x' + height);
        }
    } finally {
        await helper.close();
    }
});
