// Step 9 of the page Non-negative latent classes (Use) for the open model: the variables it publishes, buttons that take the class scores to the clustering and plot pages, Save this model (FluoViz's SaveModel: the fit
// is kept as a saved model to apply to new samples) and Apply a saved model, every download in one place, and the methods paragraph with its references (GET /{rid}/methods)
// and a Copy button.
import { computed, onMounted, watch } from 'vue';
import { FpcaFrame } from '/static/js/components/FpcaStepper.js';
import { Icon } from '/static/js/icons.js';
import { Callout } from '/static/js/components/Common.js';
import { SaveModel } from '/static/js/components/SaveModel.js';
import { go } from '/static/js/router.js';
import { toast } from '/static/js/store.js';
import { catalogue, loadCatalogue } from '/static/js/variables.js';
import { P } from './PlusState.js';
import { exportFile, loadMethods } from './PlusActions.js';
import { PlusSection, PlusGate, PlusStaleNote } from './PlusCommon.js';

export const PlusUse = {
  name: 'PlusUse',
  components: { Icon, Callout, PlusSection, SaveModel },
  setup() {
    const p = computed(() => P.res.p);
    const rid = computed(() => P.resRid);
    onMounted(() => { loadCatalogue(true); loadMethods(); });
    watch(rid, () => loadMethods());
    const vars = computed(() => {
      const r = rid.value;
      if (!r) return [];
      const pre = `res:${r}:`;
      const fromCat = catalogue.value.filter((v) => v.key.startsWith(pre));
      if (fromCat.length) return fromCat.map((v) => ({ key: v.key, name: v.key.slice(pre.length), label: v.label, units: v.units || '' }));
      return ((P.res && P.res.result.variables) || []).map((n) => ({ key: pre + n, name: n, label: n, units: '' }));
    });
    // the scores of the classes the data use (a class that may be empty is left out of the clustering, its scores say little)
    const scoreKeys = computed(() => {
      const cls = p.value.classes || [];
      const nf = cls.filter((c) => !c.dark).length;
      // 1.4.0: the log-scores (the model has the scores log-normal; on the scores themselves a few large samples dominate distances, and LDA assumes Gaussian groups)
      return cls.filter((c) => !c.empty).map((c) => `res:${rid.value}:${c.dark ? `mblfplus_logd${c.k - nf + 1}` : `mblfplus_logc${c.k + 1}`}`);
    });
    const toCluster = () => go('/cluster', { keys: scoreKeys.value.join(',') });
    const toPlots = () => go('/compare');
    const toModels = () => go('/models');
    const notConverged = computed(() => (((p.value.diagnostics || {}).verdict || {}).level) === 'bad');
    const withAbs = computed(() => (p.value.grid || []).some((g) => g.name === 'absorbance'));
    const bfp = computed(() => p.value.model.kind === 'bfp');
    const hasCov = computed(() => (p.value.covariates || []).length > 0);
    const DL = computed(() => [
      { what: 'scores', fmt: 'csv', title: 'Scores (CSV)', words: 'Per sample and class: the median score and its 90 % interval.' },
      { what: 'classes', fmt: 'csv', title: 'Classes (CSV)', words: 'The mean contribution of every class to every measurement, point by point, with its 5 %, 50 % and 95 % values (long format).' },
      { what: 'classes', fmt: 'npz', title: 'Classes (.npz)', words: 'The same as arrays (EEMs as emission by excitation), for Python or R.' },
      ...(bfp.value ? [{ what: 'spectra', fmt: 'csv', title: 'Spectra (CSV)', words: 'The emission and excitation spectra with their bands, the yields, the slack and the deviation h.' },
        { what: 'spectra', fmt: 'npz', title: 'Spectra (.npz)', words: 'The same as arrays.' }] : []),
      ...(bfp.value ? [{ what: 'openfluor', fmt: 'txt', title: 'OpenFluor model file (TXT)', words: 'The median emission and excitation spectra of the classes in the format of the OpenFluor database, to look for matching published components.' }] : []),
      ...(hasCov.value ? [{ what: 'covariates', fmt: 'csv', title: 'Covariate effects (CSV)', words: 'The ratios, the feasible ranges with the intervals of their bounds, what sets each interval, the change per unit.' }] : []),
      { what: 'noise', fmt: 'csv', title: 'Measurement error (CSV)', words: 'The posterior of the floor, coefficient of variation and sharpness against their priors, and the error as a function of the signal.' },
      { what: 'diagnostics', fmt: 'csv', title: 'Checks (CSV)', words: 'The checks of the sampler, its settings, the basis check and the versions.' },
      { what: 'samples', fmt: 'npz', title: 'Fitted samples (.npz)', words: 'Every sample’s data, fitted values and residual on the grid of the model.' },
      { what: 'samples', fmt: 'csv', title: 'Fitted samples (CSV)', words: 'The same in long format (large).' },
      { what: 'draws', fmt: 'zip', title: 'Posterior draws (.zip)', words: 'The fit as the package saves it (fit.json and fit.npz), to read again in Python with the same packages and analyse further.' },
    ]);
    const dl = (x) => exportFile(x.what, x.fmt);
    const methods = computed(() => (rid.value ? P.methods[rid.value] : null));
    const text = computed(() => (methods.value && methods.value.data ? methods.value.data.text : ''));
    const refs = computed(() => (methods.value && methods.value.data ? methods.value.data.references || [] : []));
    async function copy() {
      const t = text.value + (refs.value.length ? '\n\nReferences\n' + refs.value.join('\n') : '');
      if (!text.value) return;
      try { await navigator.clipboard.writeText(t); toast('The methods paragraph was copied.', 'ok', '', 2500); }
      catch {
        const ta = document.createElement('textarea'); ta.value = t; ta.style.position = 'fixed'; ta.style.opacity = '0'; document.body.appendChild(ta); ta.select();
        let ok = false; try { ok = document.execCommand('copy'); } catch { ok = false; }
        ta.remove(); toast(ok ? 'The methods paragraph was copied.' : 'Copying is blocked here: select the text and copy it yourself.', ok ? 'ok' : 'warn', '', 3500);
      }
    }
    return { p, rid, vars, scoreKeys, toCluster, toPlots, toModels, notConverged, withAbs, DL, dl, methods, text, refs, copy };
  },
  template: `
  <div class="col gap-12" data-mblfplus-use>
    <PlusSection title="Variables made by this model" sentence="They appear in the Plots page and in every selector of the program, under the title of this model.">
      <ul class="mblfplus-varlist" data-mblfplus-vars><li v-for="v in vars" :key="v.key" :data-name="v.name"><span class="chip">{{ v.name }}</span> <span class="small">{{ v.label }}</span><span class="muted xs" v-if="v.units"> ({{ v.units }})</span></li></ul>
    </PlusSection>
    <PlusSection title="Use the class scores" sentence="The scores are numbers like any other: send them to the clustering and classification page, or plot them. The clustering gets the log-scores (mblfplus_logc…): the model has the scores log-normal, so on their own scale a few samples with large scores would dominate every distance. Classes that may be empty are left out.">
      <div class="row wrap">
        <button type="button" class="btn primary" :disabled="!scoreKeys.length" data-mblfplus-to-cluster @click="toCluster"><Icon name="bullseye" size="16"/>Cluster the samples on their log-scores</button>
        <button type="button" class="btn" data-mblfplus-to-plots @click="toPlots"><Icon name="chart-pie" size="16"/>Plot them</button>
      </div>
      <Callout kind="info">A score is the fluorescence signal of a class, not an amount of a substance, and inside the feasible set the prior decides how the signal is shared between the classes. Distances between samples on the scores carry over better than the scores of one class alone.</Callout>
    </PlusSection>
    <PlusSection title="Keep the model" sentence="A saved model keeps the classes and the posterior of this fit (thinned to 200 draws), not your data. You can apply it to new samples, in this project or another, and use it as the first link of a classification. New samples get their class scores with intervals and a word on how typical they are; nothing is fitted again.">
      <Callout kind="critical" v-if="notConverged" data-mblfplus-save-bad>The sampler checks of this fit did not pass: a saved model would carry that into every new sample. Fit again with longer sampling before you save it.</Callout>
      <div class="row wrap">
        <SaveModel :rid="rid"/>
        <button type="button" class="btn" data-mblfplus-to-models @click="toModels"><Icon name="files-landscapes-alt" size="16"/>Apply a saved model</button>
      </div>
      <Callout kind="info" v-if="withAbs">A model with the absorbance needs the absorbance spectrum of every sample it is applied to (FluoViz reads the new samples like the training samples). Step 7 shows the samples of this project without a spectrum scored from their EEM alone.</Callout>
    </PlusSection>
    <PlusSection title="Downloads" sentence="Every file is made from this model and comes with a notes file (units, what the numbers cannot say, the state of the data).">
      <div class="fp-downloads" data-mblfplus-downloads>
        <div class="fp-dl" v-for="x in DL" :key="x.what + x.fmt"><b>{{ x.title }}</b><span class="muted xs">{{ x.words }}</span><button type="button" class="btn sm" :data-mblfplus-download="x.what + ':' + x.fmt" @click="dl(x)"><Icon name="download-alt" size="15"/>Download</button></div>
      </div>
    </PlusSection>
    <PlusSection title="Methods paragraph" sentence="A text for the methods section of a report or paper: the data, the model, the priors, the sampler, the checks and the versions, with the references. It can be pasted as it is.">
      <Callout kind="critical" v-if="methods && methods.error">{{ methods.error }}</Callout>
      <div class="fp-wait muted" v-if="methods && methods.busy && !text">Writing the text …</div>
      <template v-if="text">
        <div class="fp-recipe" data-mblfplus-methods>{{ text }}</div>
        <ul class="fp-list small" v-if="refs.length" data-mblfplus-references><li v-for="r in refs" :key="r">{{ r }}</li></ul>
        <div class="row"><button type="button" class="btn" data-mblfplus-copy @click="copy"><Icon name="copy-alt" size="15"/>Copy</button></div>
      </template>
    </PlusSection>
  </div>`,
};

export const PlusStepUse = {
  name: 'PlusStepUse',
  components: { FpcaFrame, PlusGate, PlusStaleNote, PlusUse },
  setup() { return { P, ready: computed(() => !!(P.res && P.rid && P.resRid === P.rid)) }; },
  template: `
  <FpcaFrame :n="9" no-next>
    <PlusGate/>
    <template v-if="ready"><PlusStaleNote/><PlusUse/></template>
  </FpcaFrame>`,
};
