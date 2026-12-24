import assert from 'node:assert/strict';
import { test } from 'vitest';
import {
    contrastRatio,
    meetsWcagAA,
    palette,
    relativeLuminance,
} from '../../src/styles/palette.ts';
import { theme } from '../../theme.ts';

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

for (const color of ['primary', 'secondary', 'success', 'warning', 'error', 'info']) {
    test(`the theme's text on ${color} meets WCAG AA`, () => {
        const { main, contrastText } = theme.palette[color];
        const ratio = contrastRatio(contrastText, main);
        assert.ok(ratio >= 4.5, `got ${ratio.toFixed(2)}:1 for ${contrastText} on ${main}`);
    });
}

for (const text of ['primary', 'secondary']) {
    for (const surface of ['default', 'paper']) {
        test(`the theme's ${text} text meets WCAG AA on its ${surface} background`, () => {
            const ratio = contrastRatio(
                theme.palette.text[text],
                theme.palette.background[surface],
            );
            assert.ok(ratio >= 4.5, `got ${ratio.toFixed(2)}:1`);
        });
    }
}

test('warning (amber) and error (oxide) are distinct palette colors', () => {
    assert.notEqual(palette.amber.toLowerCase(), palette.oxide.toLowerCase());
});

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
