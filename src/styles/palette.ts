// Pure palette & WCAG 2.1 contrast helpers (zero DOM/MUI dependencies so Node tests can verify ratios).
export const palette = {
    // Printer's ink: near-black with a warm cast, not blue-grey.
    ink: '#0F100E',
    inkRaised: '#171815',
    inkSunken: '#0A0B09',
    // Warm off-white. Long reading sessions; paper, not screen-blue.
    vellum: '#E9E5DA',
    graphite: '#95907F',
    rule: '#2A2B26',
    // Reserved: provenance, citations, verified grounding.
    ochre: '#D0A215',
    ochreDim: '#8A6D0E',
    // Annotation terracotta — errors, destructive actions (WCAG AA >= 4.5:1 on inkRaised).
    oxide: '#DA7050',
    // Warm amber — warnings, in-progress states (distinct from error oxide).
    amber: '#E09F3E',
    // Moss green — verified/completed states.
    moss: '#7A9A5B',
    // Cool archival slate — info/secondary accents (WCAG AA >= 4.5:1 on inkRaised & vs ink).
    slate: '#7AA0B4',
} as const;

export function relativeLuminance(hex: string): number {
    const clean = hex.replace('#', '').trim();
    const expanded =
        clean.length === 3
            ? clean
                  .split('')
                  .map((c) => c + c)
                  .join('')
            : clean;
    const n = Number.parseInt(expanded, 16);
    const channels = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((value) => {
        const srgb = value / 255;
        return srgb <= 0.04045 ? srgb / 12.92 : Math.pow((srgb + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
}

export function contrastRatio(foregroundHex: string, backgroundHex: string): number {
    const l1 = relativeLuminance(foregroundHex);
    const l2 = relativeLuminance(backgroundHex);
    const lighter = Math.max(l1, l2);
    const darker = Math.min(l1, l2);
    return (lighter + 0.05) / (darker + 0.05);
}

export function meetsWcagAA(
    foregroundHex: string,
    backgroundHex: string,
    largeText = false,
): boolean {
    return contrastRatio(foregroundHex, backgroundHex) >= (largeText ? 3.0 : 4.5);
}
