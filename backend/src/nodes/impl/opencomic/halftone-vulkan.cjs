const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');
const readline = require('node:readline');
const {spawn} = require('node:child_process');
const {randomUUID} = require('node:crypto');

const nativeFlags = new Set(['-m', '-n', '-t', '-A', '-s', '-z']);
const stages = ['artifact-removal', 'descreen-mask', 'descreen', 'upscale'];

function stageArguments(ai, step, type) {
    if (!step.model || step.custom || step.tta || step.fp32 || step.iterations) return null;
    const model = ai.model(step.model);
    if (model.type !== type || model.upscaler !== 'upscayl' || model.scaleStrategy === 'iterative') return null;
    // Read the actual weights, alignment, scale and tile from the official argument resolver.
    const flags = ai.args(step);
    const values = new Map();
    for (let j = 0; j < flags.length; j += 2) {
        if (!nativeFlags.has(flags[j]) || flags[j + 1] === undefined) return null;
        values.set(flags[j], flags[j + 1]);
    }
    const tile = Number(values.get('-t'));
    const alignment = Number(values.get('-A') ?? 1);
    const scale = Number(values.get('-z'));
    if (!Number.isInteger(tile) || tile < 32 || tile > 8192 ||
        !Number.isInteger(alignment) || alignment < 1 || alignment > 4096 ||
        !Number.isInteger(scale) || scale < 1 || scale > 4 || (type !== 'upscale' && scale !== 1) ||
        Number(values.get('-s') ?? scale) !== scale || !values.get('-m') || !values.get('-n')) return null;
    return [path.join(values.get('-m'), values.get('-n')), String(tile), String(alignment), String(scale)];
}

function modelArguments(ai, steps) {
    if (steps.length !== 3) return null;
    const [artifact, descreen, upscale] = steps;
    const mask = descreen.keepBigHalftone;
    if (!mask || mask.artifactRemoval) return null;
    const args = [];
    for (const [i, step] of [artifact, mask, descreen, upscale].entries()) {
        if (!step.model?.startsWith('opencomic-ai-')) return null;
        const config = stageArguments(ai, step, stages[i]);
        if (!config) return null;
        args.push(...config);
    }
    return args;
}

class NativeHalftones {
    constructor(ai, runtime) {
        this.ai = ai;
        this.exe = path.join(runtime, 'opencomic-halftone.exe');
        this.available = process.platform === 'win32' && process.arch === 'x64' && fs.existsSync(this.exe);
        this.closing = Promise.resolve();
    }

    async open(key, directory, args, combined) {
        await this.close();
        this.ai.closeAllDaemons();
        const folder = await fsp.mkdtemp(path.join(directory, 'halftone-'));
        let proc;
        try {
            proc = spawn(this.exe, [folder, ...args], {windowsHide: true, stdio: ['pipe', 'pipe', 'pipe']});
        } catch (error) {
            await fsp.rm(folder, {recursive: true, force: true});
            throw error;
        }
        const session = {key, folder, proc, diagnostic: ''};
        this.session = session;
        session.closed = new Promise(resolve => proc.once('close', resolve));
        proc.on('error', error => { session.diagnostic = error.message; });
        proc.stdin.on('error', error => { session.diagnostic ||= error.message; });
        proc.stderr.setEncoding('utf8').on('data', chunk => {
            session.diagnostic = (session.diagnostic + chunk).slice(-2048);
        });
        session.lines = readline.createInterface({input: proc.stdout, crlfDelay: Infinity})[Symbol.asyncIterator]();
        const greeting = (await session.lines.next()).value;
        session.gpuMask = greeting === 'ready gpu-mask';
        const ready = combined ? greeting === 'ready combined' :
            session.gpuMask || (greeting === 'ready' && typeof this.ai.halftoneSelection === 'function');
        if (!ready) {
            this.unavailableKey = key;
            this.retryAfter = Date.now() + this.ai.daemonIdleTimeout;
            throw new Error(session.diagnostic.trim() || 'Could not load the OpenComic Vulkan worker.');
        }
    }

    async close() {
        clearTimeout(this.idle);
        const session = this.session;
        if (session) {
            this.session = undefined;
            // On a page error the child may be waiting for the selection. EOF also releases that wait.
            this.closing = (async () => {
                session.proc.stdin.end();
                const kill = setTimeout(() => session.proc.kill(), 2000);
                try {
                    await session.closed;
                } finally {
                    clearTimeout(kill);
                    await fsp.rm(session.folder, {recursive: true, force: true, maxRetries: 3});
                }
            })();
        }
        await this.closing;
    }

    async render(source, dest, steps, directory, progress, combined = false) {
        if (!this.available || !directory || path.extname(dest).toLowerCase() !== '.png' ||
            /[\r\n]/u.test(source) || /[\r\n]/u.test(dest)) return false;
        const config = combined ? stageArguments(this.ai, steps[0], 'upscale') : modelArguments(this.ai, steps);
        if (!config) return false;
        const args = combined ? ['--combined', ...config] : config;
        const key = JSON.stringify([directory, ...args]);
        if (this.unavailableKey === key && Date.now() < this.retryAfter) return false;
        const meta = await this.ai.sharp(source).metadata();
        if (meta.format !== 'png' || meta.depth !== 'uchar' || meta.channels !== 3 || meta.space !== 'srgb' ||
            meta.hasProfile || meta.exif || (meta.pages ?? 1) !== 1) return false;
        clearTimeout(this.idle);
        const output = path.join(path.dirname(dest), randomUUID() + '.png');
        try {
            if (this.session?.key !== key) await this.open(key, directory, args, combined);
            const {proc, lines, folder, gpuMask} = this.session;
            const write = data => new Promise((resolve, reject) =>
                proc.stdin.write(data, error => error ? reject(error) : resolve()));
            const maskOptions = combined ? null : steps[1].keepBigHalftone;
            let request = source + '\n' + output + '\n';
            if (gpuMask) {
                // Use the library's JavaScript rounding, including fractional size percentages.
                const cutoff = Math.max(-1, Math.min(255, 255 - Math.round(meta.height * ((maskOptions.minSize ?? 1) / 100))));
                const minPixels = Math.max(1, Math.min(meta.width * meta.height + 1, Math.ceil(maskOptions.minPixels ?? 50)));
                request += cutoff + ' ' + minPixels + '\n';
            }
            await write(request);
            let applied = combined || gpuMask;
            while (true) {
                const {done, value} = await lines.next();
                if (done) throw new Error(this.session.diagnostic.trim() || 'Vulkan worker exited during inference.');
                if (value.startsWith('progress ')) {
                    const fraction = Number(value.slice(9));
                    if (Number.isFinite(fraction)) progress(fraction);
                } else if (!applied && value === 'mask ' + meta.width + ' ' + meta.height) {
                    // Previously installed helpers use the CPU selection protocol.
                    const prediction = await fsp.readFile(path.join(folder, 'prediction.raw'));
                    const selected = await this.ai.halftoneSelection(prediction, meta.width, meta.height, maskOptions);
                    await fsp.writeFile(path.join(folder, 'selection.raw'), selected);
                    await write('apply\n');
                    applied = true;
                } else if (applied && value === 'done') {
                    break;
                } else {
                    throw new Error('Unexpected Vulkan halftone worker response: ' + value);
                }
            }
            await fsp.rename(output, dest);
            this.idle = setTimeout(() => this.close().catch(console.error), this.ai.daemonIdleTimeout).unref();
            return true;
        } catch (error) {
            await this.close();
            await fsp.rm(output, {force: true});
            console.error('Using the standard OpenComic pipeline for this page:', error.message);
            return false;
        }
    }
}

module.exports = {modelArguments, NativeHalftones};
