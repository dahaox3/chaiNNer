// Each chaiNNer execution owns its GPU processes through a private stdio worker.
const {createRequire} = require('node:module');
const path = require('node:path');
const readline = require('node:readline');
const {combineModels} = require('./merge-ncnn.cjs');
const {NativeHalftones} = require('./halftone-vulkan.cjs');
const {checkInstalled} = require('./patch-daemon-tta.cjs');
const deps = createRequire(path.join(process.argv[2], 'package.json'));
const AI = deps('opencomic-ai-bin');
AI.setSharp(deps('sharp'));
AI.setModelsPath(process.argv[3]);
AI.keepIccProfile('rgb16');
const native = new NativeHalftones(AI, process.argv[2]);

const lines = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
const send = data => process.stdout.write(JSON.stringify(data) + '\n');

function registerCustom(step) {
    if (!step.custom) return;
    const {param, scale, stage} = step.custom;
    const name = path.basename(param, path.extname(param));
    AI.setCustomModel({
        key: step.model, type: stage, name, upscaler: 'upscayl', latency: 0,
        scales: [scale], scaleFiles: {[scale]: name}, modelsPath: path.dirname(param),
        folder: '.', files: [name + '.param', name + '.bin'],
        tileAlignment: 4, tileSizeFromMem: AI.tileMemoryProfiles.ESRGAN_Upscale,
    });
    delete step.custom;
}

async function main() {
    let ttaChecked = false;
    for await (const line of lines) {
        try {
            const {source, dest, steps, combinedModelsDir} = JSON.parse(line);
            const progress = value => send({progress: value});
            const pipeline = combinedModelsDir ? combineModels(AI, steps, combinedModelsDir) : steps;
            const combined = pipeline !== steps;
            if (await native.render(source, dest, pipeline, combinedModelsDir, progress, combined)) {
                send({done: true, backend: combined ? 'combined-vulkan' : 'halftone-vulkan'});
                continue;
            }
            await native.close();
            if (!ttaChecked && steps.some(step => step.tta)) {
                checkInstalled(deps.resolve('opencomic-ai-bin'));
                ttaChecked = true;
            }
            pipeline.forEach(registerCustom);
            await AI.pipeline(source, dest, pipeline, progress);
            send({done: true});
        } catch (error) {
            send({error: String(error.message || error)});
        }
    }
}
main().finally(async () => {
    try { await native.close(); } finally { AI.closeAllDaemons(); }
}).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
