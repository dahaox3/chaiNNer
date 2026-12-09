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

function overlapHalftoneAnalysis(source) {
    const newline = source.includes('\r\n') ? '\r\n' : '\n';
    const adapt = block => block.replaceAll('\n', newline);
    for (const [before, after] of [
        [keepSignature, updatedSignature],
        [selection, scheduledSelection],
        [sequentialStage, scheduledStage],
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
