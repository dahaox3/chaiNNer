// In the pinned OpenComic runtime, both the mask and descreen models read the
// same stage input. Start descreening after GPU mask inference, then analyze
// the mask on the CPU while the GPU descreens. Composite after both finish.
const keepSignature = 'async function keep(source, dest, options, progress) {';
const updatedSignature = 'async function keep(source, dest, options, progress, renderDescreen) {';
const selection = `    if (debug$1)
        console.time('histogram');
    const { mask, width, height, peaks } = await histogram(maskDest, 5);
    if (debug$1)
        console.timeEnd('histogram');
    if (debug$1)
        console.time('maxComponents');
    const filteredMask = maxComponents(mask, width, height, options.minPixels ?? 50);
    if (debug$1)
        console.timeEnd('maxComponents');`;
const scheduledSelection = `    const [rendered, analyzed] = await Promise.allSettled([
        renderDescreen?.(),
        (async () => {
${selection.split('\n').map(line => '        ' + line).join('\n')}
            return { width, height, filteredMask };
        })(),
    ]);
    if (rendered.status === 'rejected') throw rendered.reason;
    if (analyzed.status === 'rejected') throw analyzed.reason;
    const { width, height, filteredMask } = analyzed.value;`;
const sequentialStage = `            await OpenComicAI.image(source, intermediateDest, step, _progress);
            if (step.keepBigHalftone && step.model && OpenComicAI.model(step.model).type === 'descreen')
                await keepBigHalftone.keep(source, intermediateDest, step.keepBigHalftone);`;
const scheduledStage = `            const render = () => OpenComicAI.image(source, intermediateDest, step, _progress);
            if (step.keepBigHalftone && step.model && OpenComicAI.model(step.model).type === 'descreen')
                await keepBigHalftone.keep(source, intermediateDest, step.keepBigHalftone, undefined, render);
            else
                await render();`;

// For the native path the mask model already supplies its green channel.
// Keep the pinned library's histogram, connected components and size cutoff.
const nativeSelection = `class OpenComicAI {
    static async halftoneSelection(data, width, height, options) {
        const { mask } = await histogram({ greenChannel: data, width, height }, 5);
        const { components } = maxComponents(mask, width, height, options.minPixels ?? 50);
        const cutoff = 255 - Math.round(height * ((options.minSize ?? 1) / 100));
        const selected = Buffer.alloc(width * height);
        for (const component of components) {
            if (component.color > cutoff) continue;
            // copyExpandedPixels restores each selected pixel and its 8 neighbors.
            for (const [x, y] of component.pixelsCoord) {
                const left = Math.max(0, x - 1);
                const right = Math.min(width, x + 2);
                for (let row = Math.max(0, y - 1); row <= Math.min(height - 1, y + 1); row++) {
                    selected.fill(255, row * width + left, row * width + right);
                }
            }
        }
        return selected;
    }`;

function overlapHalftoneAnalysis(source) {
    const newline = source.includes('\r\n') ? '\r\n' : '\n';
    const adapt = block => block.replaceAll('\n', newline);
    for (const [before, after] of [
        [keepSignature, updatedSignature],
        [selection, scheduledSelection],
        [sequentialStage, scheduledStage],
        ['async function loadImage(source) {', `async function loadImage(source) {
    if (source.greenChannel instanceof Uint8Array) {
        const { greenChannel: data, width, height } = source;
        if (data.length !== width * height) throw new Error('Invalid halftone mask dimensions.');
        return { data, width, height };
    }`],
        ['class OpenComicAI {', nativeSelection],
    ]) {
        const original = adapt(before);
        const patched = adapt(after);
        if (source.includes(patched)) continue;
        if (source.split(original).length !== 2)
            throw new Error('Unexpected OpenComic halftone pipeline. Review the runtime patch.');
        source = source.replace(original, () => patched);
    }
    return source;
}

module.exports = {overlapHalftoneAnalysis};
