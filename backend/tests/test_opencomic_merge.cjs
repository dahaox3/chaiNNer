const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {combineModels, mergeParams} = require('../src/nodes/impl/opencomic/merge-ncnn.cjs');

const PARAM = '7767517\n2 2\nInput in0 0 1 in0\nMish activation 1 1 in0 out0\n';

test('join RGB graphs in order with an 8-bit boundary', () => {
    const lines = mergeParams([PARAM, PARAM, PARAM]).trim().split('\n');
    assert.equal(lines[1], '14 14');
    assert.equal(lines.filter(line => line.startsWith('Input')).length, 1);
    assert.match(lines[3], /Mish s0_activation 1 1 in0 s0_out0/u);
    assert.match(lines[4], /Clip q0_0 1 1 s0_out0 q0_0/u);
    assert.match(lines[9], /Mish s1_activation 1 1 q0_4 s1_out0/u);
    assert.match(lines.at(-1), /Mish s2_activation 1 1 q1_4 out0/u);
    assert.throws(() => mergeParams([PARAM.replace('out0', 'other'), PARAM]), /in0\/out0/u);
});

test('compose native weights once, using alignment and precision from the native arguments', t => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'opencomic-combine-test-'));
    t.after(() => fs.rmSync(directory, {recursive: true, force: true}));
    for (const [i, name] of ['a', 'b'].entries()) {
        fs.writeFileSync(path.join(directory, name + '.param'), PARAM);
        fs.writeFileSync(path.join(directory, name + '.bin'), Buffer.from([i]));
    }
    const custom = {};
    const ai = {
        model: () => ({upscaler: 'upscayl'}),
        args: s => ['-m', directory, '-n', s.model.at(-1), '-A', s.scale === 2 ? '16' : '4', '-z', String(s.scale || 1), ...(s.fp32 ? ['-p'] : [])],
        models: {custom},
        setCustomModel: m => { custom[m.key] = m; },
        tileMemoryProfiles: {ESRGAN_Upscale: '128:970,256:2963'},
    };
    const a = {model: 'opencomic-ai-a', tileSize: 512};
    const b = {model: 'opencomic-ai-b', scale: 2};
    const [combined] = combineModels(ai, [a, b], directory);
    assert.equal(combined.scale, 2);
    assert.equal(combined.tileSize, 512);
    assert.equal(custom[combined.model].tileAlignment, 16);
    assert.deepEqual(fs.readFileSync(path.join(directory, combined.model + '.bin')), Buffer.from([0, 1]));
    assert.deepEqual(combineModels(ai, [a, b], directory), [combined]);
    assert.equal(Object.keys(custom).length, 1);
    assert.throws(() => combineModels(ai, [{...a, tta: true}, b], directory), /TTA/u);
    assert.throws(() => combineModels(ai, [a, {...b, fp32: true}], directory), /one precision/u);
});

test('keep the masked descreen stage and its neighbors separate', () => {
    const ai = {model: () => assert.fail('The masked pipeline must not build a merged model')};
    const steps = [
        {model: 'opencomic-ai-artifact-removal-balanced-v4-preview', tileSize: 512},
        {
            model: 'opencomic-ai-descreen-hard-balanced-v4-preview',
            tileSize: 512,
            keepBigHalftone: {model: 'opencomic-ai-descreen-mask-fast-v4', minSize: 3, tileSize: 512},
        },
        {model: 'opencomic-ai-upscale-balanced-v3', scale: 2, tileSize: 512},
    ];
    assert.strictEqual(combineModels(ai, steps), steps);
});
