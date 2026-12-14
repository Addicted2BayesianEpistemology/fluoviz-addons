// Non-negative latent classes (add-on): one page — the settings, the Stan engine, what will be fitted, the fit with its progress, and a fitted model in six tabs.  Loaded by
// FluoViz at run time from /addon-web/mblfplus/web/page.js (manifest `provides.nav`); the shared components of FluoViz are imported with absolute addresses, the add-on's own
// files with relative ones.  Everything the page knows lives in components/PlusState.js.
import { computed, watch, onMounted, onActivated } from 'vue';
import { Icon } from '/static/js/icons.js';
import { store, toast } from '/static/js/store.js';
import { go } from '/static/js/router.js';
import { debounce, loadCss } from '/static/js/util.js';
import { JobBar } from '/static/js/components/JobBar.js';
import { ResultBar } from '/static/js/components/ResultBar.js';
import { loadCatalogue } from '/static/js/variables.js';
import { P, jobs, TAB, settingsFromParams } from './components/PlusState.js';
import { loadDefaults, loadEngine, loadResult, runFit } from './components/PlusActions.js';
import { PlusSettingsCard, PlusEngineCard, PlusCheckCard, PlusFitCard } from './components/PlusSettings.js';
import { PlusResults } from './components/PlusResults.js';

loadCss('/static/css/page-decomp.css');
loadCss('/static/css/page-fpca.css');
loadCss(new URL('./css/page-mblfplus.css', import.meta.url).pathname);

export default {
  name: 'MblfplusPage',
  components: { Icon, JobBar, ResultBar, PlusSettingsCard, PlusEngineCard, PlusCheckCard, PlusFitCard, PlusResults },
  setup() {
    const refresh = () => { loadCatalogue(); loadDefaults(); loadEngine(); };
    onMounted(refresh);
    onActivated(refresh);
    watch(() => store.samplesRev, debounce(() => { loadDefaults(); P.check.key = ''; if (P.rid) loadResult(P.rid, true); }, 250));
    watch(() => P.rid, (r) => loadResult(r), { immediate: true });
    const rid = computed({ get: () => P.rid, set: (v) => { P.rid = v; } });
    async function recompute(cur) {
      const res = await runFit(cur.params, { replace: cur.id });
      if (res) toast(`The model ${res.rid} was fitted again with the same settings, on the current data.`, 'ok', '', 5000);
    }
    function useSettings() {
      if (!P.res) return;
      P.set = settingsFromParams(P.res.result.params || {});
      toast('The settings of this model are in the settings card.', 'info', '', 3000);
    }
    const running = computed(() => jobs.fit.state.running);
    return { P, rid, recompute, useSettings, running, go, TAB };
  },
  template: `
  <div class="mblfplus-page" data-mblfplus-page :data-busy="running ? '1' : '0'">
    <div class="page-head"><div><h1 class="h1">Non-negative latent classes (add-on) <span class="fp-exp" data-mblfplus-addon-pill>add-on</span></h1>
      <p class="lead">A few <b>non-negative classes</b> describe your EEMs (and, if you wish, the absorbance spectra): every sample is a sum of the classes, each with its own <b>score</b>. <b>MvtBLF+</b> lets each class take any non-negative shape; <b>BFP</b>, a Bayesian PARAFAC, makes each class an emission spectrum times an excitation spectrum. The model is Bayesian: every shape, score and covariate effect has a <b>credible interval</b>, the <b>measurement error</b> is learned from the data, and the page shows the range of solutions the data alone cannot tell apart.</p></div>
      <div class="row"><button type="button" class="btn quiet sm" data-mblfplus-howto @click="go('/help', { tab: TAB })"><Icon name="question-circle" size="16"/>How to read this</button></div></div>

    <ResultBar kind="mblfplus" v-model="rid" noun="non-negative latent class model" recompute-label="Fit again with the same settings" @recompute="recompute" data-mblfplus-resultbar/>

    <div class="mblfplus-top">
      <div class="col gap-12"><PlusSettingsCard/></div>
      <div class="col gap-12"><PlusEngineCard/><PlusCheckCard/><PlusFitCard/></div>
    </div>

    <div class="row wrap mblfplus-res-head" v-if="P.res">
      <h2 class="h2" style="margin:0">{{ P.res.result.title || P.res.result.id }}</h2><span class="grow"></span>
      <button type="button" class="btn quiet sm" data-mblfplus-use-settings @click="useSettings"><Icon name="corner-up-left" size="15"/>Put the settings of this model in the card</button>
    </div>
    <PlusResults/>
  </div>`,
};
