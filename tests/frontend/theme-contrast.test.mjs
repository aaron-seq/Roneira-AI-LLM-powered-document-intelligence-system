import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';
import {
    contrastRatio,
    meetsWcagAA,
    palette,
    relativeLuminance,
} from '../../src/styles/palette.ts';

test('relativeLuminance and contrastRatio match WCAG 2.1 reference bounds', () => {
    assert.equal(relativeLuminance('#000000'), 0);
    assert.equal(relativeLuminance('#FFFFFF'), 1);
    assert.equal(Math.round(contrastRatio('#000000', '#FFFFFF')), 21);
});

for (const token of ['vellum', 'graphite', 'ochre', 'oxide', 'amber', 'moss', 'slate']) {
    for (const surface of ['ink', 'inkRaised', 'inkSunken']) {
        test(`${token} (${palette[token]}) meets WCAG AA >= 4.5:1 on ${surface} (${palette[surface]})`, () => {
            const ratio = contrastRatio(palette[token], palette[surface]);
            assert.ok(
                ratio >= 4.5,
                `Expected ${token} (${palette[token]}) on ${surface} (${palette[surface]}) to be >= 4.5:1, got ${ratio.toFixed(2)}:1`,
            );
            assert.equal(meetsWcagAA(palette[token], palette[surface]), true);
        });
    }
}

test('primary contrastText (ink) on ochre achieves >= 4.5:1 while white/vellum fails', () => {
    const darkOnOchre = contrastRatio(palette.ink, palette.ochre);
    const vellumOnOchre = contrastRatio(palette.vellum, palette.ochre);
    assert.ok(darkOnOchre >= 4.5, `Expected ink on ochre >= 4.5:1, got ${darkOnOchre.toFixed(2)}:1`);
    assert.ok(vellumOnOchre < 4.5, `Expected vellum on ochre < 4.5:1, got ${vellumOnOchre.toFixed(2)}:1`);
});

test('secondary contrastText (ink) on slate achieves >= 4.5:1', () => {
    const darkOnSlate = contrastRatio(palette.ink, palette.slate);
    assert.ok(darkOnSlate >= 4.5, `Expected ink on slate >= 4.5:1, got ${darkOnSlate.toFixed(2)}:1`);
});

test('warning (amber) and error (oxide) are distinct palette colors', () => {
    assert.notEqual(palette.amber.toLowerCase(), palette.oxide.toLowerCase());
});

// theme.ts is written for Vite's resolver; point Node at the same two files.
const forNode = {
    './src/styles/palette': './src/styles/palette.ts',
    '@mui/material/styles': '@mui/material/node/styles/index.js',
};
registerHooks({
    resolve: (specifier, context, next) => next(forNode[specifier] ?? specifier, context),
});
const { theme } = await import('../../theme.ts');

// MUI's default hover is the darkened colour, where ink drops below 4.5:1.
for (const [component, slot, selector] of [
    ['MuiButton', 'containedPrimary', '&:hover'],
    ['MuiButton', 'containedError', '&:hover'],
    ['MuiChip', 'filledPrimary', '&.MuiChip-clickable:hover'],
    ['MuiChip', 'filledPrimary', '&.MuiChip-clickable.Mui-focusVisible'],
]) {
    test(`${component} ${slot} keeps ink text >= 4.5:1 on ${selector}`, () => {
        const style = theme.components[component].styleOverrides[slot]?.[selector];
        assert.ok(style?.backgroundColor, 'no override, so MUI falls back to the dark shade');
        const ratio = contrastRatio(palette.ink, style.backgroundColor);
        assert.ok(ratio >= 4.5, `got ${ratio.toFixed(2)}:1 on ${style.backgroundColor}`);
    });
}
