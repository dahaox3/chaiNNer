// Join OpenComic NCNN graphs while retaining the 8-bit boundary between stages.
const fs = require('node:fs');
const path = require('node:path');
const {createHash} = require('node:crypto');

const QUANTIZE = [
    ['Clip', '0=0 1=1'],
    ['BinaryOp', '0=2 1=1 2=255.0'],
    ['BinaryOp', '0=0 1=1 2=0.5'],
    ['UnaryOp', '0=2'], // floor
    ['BinaryOp', '0=2 1=1 2=0.00392156862745098'],
];

function mergeParams(sources) {
    const layers = [];
    const blobs = new Set();
    for (const [stage, source] of sources.entries()) {
        const [magic, count, ...lines] = source.trim().split(/\r?\n/u);
        if (magic !== '7767517' || Number(count?.split(/\s+/u)[0]) !== lines.length) {
            throw new Error('Invalid NCNN parameter file.');
        }
        const prefix = `s${stage}_`;
        const last = stage === sources.length - 1;
        const rows = lines.map(line => line.trim().split(/\s+/u));
        const inputs = rows.filter(row => row[0] === 'Input');
        if (inputs.length !== 1 || inputs[0][2] !== '0' || inputs[0][3] !== '1' || inputs[0][4] !== 'in0' ||
            !rows.some(row => row.slice(4 + Number(row[2]), 4 + Number(row[2]) + Number(row[3])).includes('out0'))) {
            throw new Error('Combine Models requires a single in0/out0 RGB network per stage.');
        }

        function rename(blob) {
            if (blob === 'in0') return stage === 0 ? 'in0' : `q${stage - 1}_${QUANTIZE.length - 1}`;
            if (blob === 'out0' && last) return 'out0';
            return prefix + blob;
        }

        for (const [type, name, bottom, top, ...values] of rows) {
            if (stage > 0 && type === 'Input') continue;
            const end = Number(bottom) + Number(top);
            const connections = values.slice(0, end).map(rename);
            for (const blob of connections) blobs.add(blob);
            layers.push([type, prefix + name, bottom, top, ...connections, ...values.slice(end)].join(' '));
        }
        if (!last) {
            let previous = prefix + 'out0';
            for (const [i, [type, args]] of QUANTIZE.entries()) {
                const next = `q${stage}_${i}`;
                layers.push(`${type} ${next} 1 1 ${previous} ${next} ${args}`);
                blobs.add(next);
                previous = next;
            }
        }
    }
    return `7767517\n${layers.length} ${blobs.size}\n${layers.join('\n')}\n`;
}

function argValue(args, flag) {
    const index = args.indexOf(flag);
    return index === -1 ? undefined : args[index + 1];
}

function combineModels(ai, steps, directory) {
    // Restoring big halftones needs the descreen input and output before upscaling.
    // Keep the official pipeline's mask and compositing steps in that case.
    if (steps.some(step => step.keepBigHalftone)) return steps;

    const unsupported = 'Combine Models requires built-in OpenComic NCNN models with TTA disabled.';
    const configs = steps.map(step => {
        if (step.custom || !step.model.startsWith('opencomic-ai-') || step.tta || step.iterations) {
            throw new Error(unsupported);
        }
        const model = ai.model(step.model);
        if (model.upscaler !== 'upscayl' || model.scaleStrategy === 'iterative') throw new Error(unsupported);
        const args = ai.args(step);
        const base = path.join(argValue(args, '-m'), argValue(args, '-n'));
        return {
            param: base + '.param',
            weights: base + '.bin',
            scale: Number(argValue(args, '-z')),
            alignment: Number(argValue(args, '-A') ?? 1),
            fp32: args.includes('-p'),
        };
    });
    if (configs.some(c => c.fp32 !== configs[0].fp32)) {
        throw new Error('Combine Models requires one precision for the entire chain. Enable Force FP32 for all stages.');
    }
    const scale = configs.reduce((total, c) => total * c.scale, 1);
    const tileAlignment = Math.max(...configs.map(c => c.alignment));
    if (!Number.isSafeInteger(scale) || scale < 1 ||
        configs.some(c => !Number.isSafeInteger(c.alignment) || c.alignment < 1 || tileAlignment % c.alignment)) {
        throw new Error('The selected OpenComic models have incompatible scales or tile alignments.');
    }
    const identity = configs.flatMap(c => [c.param, c.weights].map(file => {
        const stat = fs.statSync(file);
        return [file, stat.size, stat.mtimeMs];
    }));
    const key = 'local-opencomic-' + createHash('sha256').update(JSON.stringify(identity)).digest('hex').slice(0, 24);
    if (!Object.hasOwn(ai.models.custom, key)) {
        const param = path.join(directory, key + '.param');
        const weights = path.join(directory, key + '.bin');
        fs.writeFileSync(param, mergeParams(configs.map(c => fs.readFileSync(c.param, 'utf8'))));
        const out = fs.openSync(weights, 'w');
        try {
            for (const c of configs) fs.writeFileSync(out, fs.readFileSync(c.weights));
        } finally {
            fs.closeSync(out);
        }
        ai.setCustomModel({
            key, type: 'upscale', name: 'OpenComic Combined', upscaler: 'upscayl', latency: 0,
            scales: [scale], scaleFiles: {[scale]: key}, modelsPath: directory,
            folder: '.', files: [key + '.param', key + '.bin'], tileAlignment,
            tileSizeFromMem: ai.tileMemoryProfiles.ESRGAN_Upscale,
        });
    }
    return [{model: key, scale, tileSize: steps[0].tileSize, fp32: configs[0].fp32}];
}

module.exports = {combineModels, mergeParams};
