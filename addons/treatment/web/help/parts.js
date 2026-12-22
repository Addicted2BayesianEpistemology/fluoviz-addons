// The words and links of the Help guide of the add-on "Treatment".
import { Callout } from '/static/js/components/Common.js';
import { helpParts } from '/addon-web/common/web/help.js';

/** The Help tab of this guide (the address is  #/help?tab=addon:treatment:treatment&topic=<page>). */
export const TAB = 'addon:treatment:treatment';
const { Ui, GLink, PLink } = helpParts(TAB);
export const parts = { Ui, GLink, PLink, Callout };
