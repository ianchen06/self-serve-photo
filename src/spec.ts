// US passport photo requirements (U.S. Department of State).
// All lengths in inches unless noted.

export const DPI = 300;

/** Finished photo is 2 x 2 inches. */
export const PHOTO_IN = 2;
/** Photo edge in pixels at print resolution (600 px = also the minimum digital size). */
export const PHOTO_PX = PHOTO_IN * DPI;

/** Head height, bottom of chin to top of head (including hair). */
export const HEAD_MIN_IN = 1;
export const HEAD_MAX_IN = 1 + 3 / 8;
/** Aim for the middle of the allowed range so small errors stay compliant. */
export const HEAD_TARGET_IN = (HEAD_MIN_IN + HEAD_MAX_IN) / 2;

/** Eye line, measured up from the bottom edge of the photo. */
export const EYE_MIN_IN = 1 + 1 / 8;
export const EYE_MAX_IN = 1 + 3 / 8;
export const EYE_TARGET_IN = (EYE_MIN_IN + EYE_MAX_IN) / 2;

/** Leave at least this much space above the hair. */
export const MIN_TOP_MARGIN_IN = 0.08;

/** 4 x 6 inch print sheet, landscape. */
export const SHEET_W_PX = 6 * DPI;
export const SHEET_H_PX = 4 * DPI;

export const inToPx = (inches: number): number => inches * DPI;
export const pxToIn = (px: number): number => px / DPI;
