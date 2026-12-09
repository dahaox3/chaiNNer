// opencomic-ai-bin 1.6.4 configures the native network before the first image.
// Put TTA in initArgs, which are also the key for reusing a daemon.
const fs = require('node:fs');
const path = require('node:path');
const {randomUUID} = require('node:crypto');
const {createRequire} = require('node:module');
const {overlapHalftoneAnalysis} = require('./patch-halftone.cjs');

const original = "const initFlags = ['-m', '-n', '-g', '-z', '-t', '-y', '-u', '-k', '-p', '-A', '--tile-profile'];";
const corrected = original.replace("'-p'", "'-x', '-p'");

function checkInstalled(entry) {
    if (!fs.readFileSync(entry, 'utf8').includes(corrected)) {
        throw new Error('This OpenComic runtime needs the daemon TTA fix. Run install-windows.ps1 for this runtime; see OPENCOMIC.md.');
    }
}

function patchRuntime(directory) {
    const deps = createRequire(path.resolve(directory, 'package.json'));
    const dist = path.dirname(deps.resolve('opencomic-ai-bin'));
    const pkg = JSON.parse(fs.readFileSync(path.join(dist, '..', 'package.json'), 'utf8'));
    if (pkg.version !== '1.6.4') throw new Error('Review the runtime patches before installing opencomic-ai-bin ' + pkg.version);
    const updates = new Map();
    for (const name of ['index.cjs', 'index.mjs']) {
        const entry = path.join(dist, name);
        const source = fs.readFileSync(entry, 'utf8');
        let updated = overlapHalftoneAnalysis(source);
        if (!updated.includes(corrected)) {
            if (updated.split(original).length !== 2) throw new Error('Unexpected daemon flag layout in ' + entry);
            updated = updated.replace(original, corrected);
        }
        if (updated !== source) updates.set(entry, updated);
    }
    for (const [entry, updated] of updates) {
        const tmp = entry + '.' + randomUUID() + '.tmp';
        try {
            fs.writeFileSync(tmp, updated, {flag: 'wx'});
            fs.renameSync(tmp, entry);
        } finally {
            fs.rmSync(tmp, {force: true});
        }
    }
}

module.exports = {checkInstalled, patchRuntime};
if (require.main === module) patchRuntime(process.argv[2]);
