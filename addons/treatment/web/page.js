// Both sidebar entries of the add-on open this module, and it shows the page of the address.  FluoViz (1.3.2 to 1.3.4) keeps ONE page for every add-on, so two entries with modules of their
// own would both show the one that was opened first.  This works with or without that limit.
import { shallowRef, watch } from 'vue';
import { route } from '/static/js/router.js';
import RemovalsPage from './removals.js';
import DosesPage from './doses.js';

const PAGES = { '/removals': RemovalsPage, '/doses': DosesPage };

export default {
  name: 'TreatmentPage',
  setup() {
    const page = shallowRef(PAGES[route.path] || RemovalsPage);
    watch(() => route.path, (p) => { if (PAGES[p]) page.value = PAGES[p]; });          // (another page of FluoViz: this one waits as it was left)
    return { page };
  },
  template: `<KeepAlive><component :is="page"/></KeepAlive>`,
};
