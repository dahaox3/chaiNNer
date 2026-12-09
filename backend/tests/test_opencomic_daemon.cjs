const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {createRequire} = require('node:module');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {checkInstalled} = require('../src/nodes/impl/opencomic/patch-daemon-tta.cjs');
const {modelArguments, NativeHalftones} = require('../src/nodes/impl/opencomic/halftone-vulkan.cjs');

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
