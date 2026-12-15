// Non-negative latent classes (add-on): a page of nine steps, like the Functional PCA page and the add-ons mblf, som and autoencoders: 1 What to model, 2 Domain,
// 3 Basis, 4 Model and sampler (with the scan "How many classes, and which model"), 5 Fit, 6 Results (Classes, Scores, Covariates, Measurement error, Samples),
// 7 Prediction, 8 Checks, 9 Use.  Loaded by FluoViz at run time from /addon-web/mblfplus/web/page.js (manifest `provides.nav`); the shared components of FluoViz are
// imported with absolute addresses, the add-on's own files with relative ones.  Everything the page knows lives in components/PlusState.js; FluoViz's stepper and step
// frame read it through `provideFpca(ctx)`.
import { computed, watch, onMounted, onActivated } from 'vue';
import { Icon } from '/static/js/icons.js';
import { store, toast } from '/static/js/store.js';
import { go } from '/static/js/router.js';
import { debounce, loadCss } from '/static/js/util.js';
import { JobBar } from '/static/js/components/JobBar.js';
import { ResultBar } from '/static/js/components/ResultBar.js';
import { loadCatalogue } from '/static/js/variables.js';
import { provideFpca } from '/static/js/components/FpcaCtx.js';
import { FpcaStepper } from '/static/js/components/FpcaStepper.js';
import { P, jobs, TAB, ctx, goStep, syncProject, projectKey } from './components/PlusState.js';
import { loadDefaults, loadEngine, loadResult, runFit, forgetResult, useSettingsOf } from './components/PlusActions.js';
import { PlusStepWhat, PlusStepDomain, PlusStepBasis } from './components/PlusSteps.js';
import { PlusStepModel } from './components/PlusModel.js';
import { PlusStepFit } from './components/PlusFit.js';
import { PlusStepResults } from './components/PlusResults.js';
import { PlusStepPredict } from './components/PlusPredict.js';
import { PlusStepChecks } from './components/PlusChecks.js';
import { PlusStepUse } from './components/PlusUse.js';

loadCss('/static/css/page-decomp.css');
loadCss('/static/css/page-fpca.css');
loadCss(new URL('./css/page-mblfplus.css', import.meta.url).pathname);

export default {
  name: 'MblfplusPage',
  components: { Icon, JobBar, ResultBar, FpcaStepper, PlusStepWhat, PlusStepDomain, PlusStepBasis, PlusStepModel, PlusStepFit, PlusStepResults, PlusStepPredict, PlusStepChecks, PlusStepUse },
  setup() {
    provideFpca(ctx);
    const refresh = () => { loadCatalogue(); loadDefaults(); loadEngine(); };
    syncProject();                                                        // another project since the page was last made: its own choices, no old answers
    watch(() => [store.epoch, projectKey()], () => { if (syncProject()) refresh(); });
    onMounted(refresh);
    onActivated(() => { syncProject(); refresh(); });
    watch(() => store.samplesRev, debounce(() => { loadDefaults(); P.check.key = ''; P.domain.key = ''; P.preview.key = ''; if (P.rid) loadResult(P.rid, true); }, 250));
    watch(() => P.rid, (r) => loadResult(r), { immediate: true });
    // another model chosen in the bar: show its results
    const rid = computed({ get: () => P.rid, set: (v) => { const prev = P.rid; P.rid = v; if (prev && v && prev !== v && P.step < 6) goStep(6); } });
    async function recompute(cur) {
      const res = await runFit(cur.params, { replace: cur.id });
      if (res) toast(`The model ${res.rid} was fitted again with the same settings, on the current data.`, 'ok', '', 5000);
    }
    function deleted(id) { forgetResult(id); loadCatalogue(true); }
    const fitting = computed(() => jobs.fit.state.running);
    const scanning = computed(() => jobs.scan.state.running);
    const hasRes = computed(() => !!(P.res && P.rid && P.resRid === P.rid));
    return { P, rid, recompute, deleted, fitting, scanning, hasRes, jobs, go, TAB, useSettings: () => useSettingsOf(P.res, 4) };
  },
  template: `
  <div class="fp-page mblfplus-page" data-mblfplus-page :data-step="P.step" :data-busy="fitting || scanning ? '1' : '0'">
    <div class="page-head"><div><h1 class="h1">Non-negative latent classes (add-on) <span class="fp-exp" data-mblfplus-addon-pill>add-on</span></h1>
      <p class="lead">A few <b>non-negative classes</b> describe your EEMs (and, if you wish, the absorbance spectra): every sample is a sum of the classes, each with its own <b>score</b>. <b>MvtBLF+</b> lets each class take any non-negative shape; <b>BFP</b>, a Bayesian PARAFAC, makes each class an emission spectrum times an excitation spectrum. The model is Bayesian: every shape, score and covariate effect has a <b>credible interval</b>, the <b>measurement error</b> is learned from the data, and the page shows the range of solutions the data alone cannot tell apart. Follow the nine steps.</p></div>
      <div class="row"><button type="button" class="btn quiet sm" data-mblfplus-howto @click="go('/help', { tab: TAB })"><Icon name="question-circle" size="16"/>How to read this</button></div></div>

    <ResultBar kind="mblfplus" v-model="rid" noun="non-negative latent class model" recompute-label="Fit again with the same settings" @recompute="recompute" @deleted="deleted" data-mblfplus-resultbar/>
    <div class="row wrap mblfplus-res-head" v-if="hasRes && P.step >= 6">
      <b class="small">{{ P.res.result.title || P.res.result.id }}</b><span class="grow"></span>
      <button type="button" class="btn quiet sm" data-mblfplus-use-settings @click="useSettings"><Icon name="corner-up-left" size="15"/>Put the settings of this model in steps 1 to 4</button>
    </div>
    <JobBar v-if="fitting && P.step !== 5" :job="jobs.fit" label="Fitting the model"/>
    <JobBar v-if="scanning && P.step !== 4" :job="jobs.scan" label="Comparing the models"/>
    <FpcaStepper/>
    <PlusStepWhat v-if="P.step === 1"/>
    <PlusStepDomain v-else-if="P.step === 2"/>
    <PlusStepBasis v-else-if="P.step === 3"/>
    <PlusStepModel v-else-if="P.step === 4"/>
    <PlusStepFit v-else-if="P.step === 5"/>
    <PlusStepResults v-else-if="P.step === 6"/>
    <PlusStepPredict v-else-if="P.step === 7"/>
    <PlusStepChecks v-else-if="P.step === 8"/>
    <PlusStepUse v-else-if="P.step === 9"/>
  </div>`,
};
