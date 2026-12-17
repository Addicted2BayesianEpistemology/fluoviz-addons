// Step 5 of the page Non-negative latent classes: the Stan engine (prepare, remove), a summary of what will be fitted (the choices of steps 1 to 4 and the answer of POST
// /check), the seed and the title, and Fit / Cancel with the progress of the chains.  After a fit the page opens step 6.
import { computed, watch, onMounted } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Field, NumField, Switch, Callout } from '/static/js/components/Common.js';
import { JobBar } from '/static/js/components/JobBar.js';
import { FpcaFrame } from '/static/js/components/FpcaStepper.js';
import { FpcaExplain } from '/static/js/components/FpcaCommon.js';
import { fmtDuration } from '/static/js/util.js';
import { P, jobs, KINDS, NOISES, PRESETS, ctx, goStep } from './PlusState.js';
import { loadEngine, prepareEngine, removeEngine, runFit, cancelFit, currentCheckKey } from './PlusActions.js';
import { PlusStat, nTxt, pct, num, plural, listWords } from './PlusCommon.js';
import { useCheck, PlusBasisTable } from './PlusSteps.js';
import { timeWords } from './PlusPoints.js';

// ---------------------------------------------------------------- the Stan engine
export const PlusEngineCard = {
  name: 'PlusEngineCard',
  components: { Icon, JobBar, Callout },
  setup() {
    onMounted(() => loadEngine());
    const E = computed(() => P.engine);
    const running = computed(() => jobs.engine.state.running);
    const where = computed(() => (!E.value ? '' : { private: 'This add-on’s own engine.', shared: 'The engine of the add-on Multimodal latent factors is used: nothing was downloaded.', given: 'An engine given by the set-up of this computer is used.' }[E.value.source] || ''));
    return { E, P, running, jobs, where, prepare: prepareEngine, remove: removeEngine, num };
  },
  template: `
  <div class="card flat mblfplus-engine" data-mblfplus-engine :data-state="E ? E.state : 'unknown'">
    <div class="card-head"><h3><Icon name="cog" size="16"/> The Stan engine</h3></div>
    <div class="card-body col gap-8">
      <p class="small" v-if="!E && !P.engineError">Asking the server …</p>
      <template v-if="E">
        <p class="small" :class="{ ok: E.state === 'ready' }" data-mblfplus-engine-message>{{ E.message }}</p>
        <p class="muted xs" v-if="E.state === 'ready' && where">{{ where }}<span v-if="E.size_mb"> It takes {{ num(E.size_mb, 3) }} MB.</span></p>
        <p class="muted xs">The posterior is sampled by Stan (CmdStan), which needs a C++ compiler. They live in a private environment, outside FluoViz’s own. It is prepared once; the first fit of each model then compiles it (about a minute), later fits start at once.</p>
        <div class="row wrap">
          <button type="button" class="btn primary" v-if="E.state === 'missing'" :disabled="running" data-mblfplus-engine-prepare @click="prepare"><Icon name="download-alt" size="16"/>Prepare the Stan engine (about {{ E.download_mb }} MB, once)</button>
          <button type="button" class="btn danger" v-if="running" @click="jobs.engine.cancel()"><Icon name="stop-circle" size="16"/>Cancel</button>
          <button type="button" class="btn quiet sm" v-if="E.state === 'ready' && E.source !== 'given'" data-mblfplus-engine-remove @click="remove">Remove the Stan engine</button>
        </div>
        <JobBar :job="jobs.engine" label="Preparing the Stan engine"/>
        <Callout kind="critical" v-if="E.state === 'unavailable'">{{ E.message }}</Callout>
      </template>
      <Callout kind="warning" v-if="P.engineError" data-mblfplus-engine-error>{{ P.engineError }}</Callout>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- what will be fitted
const MODE_NICE = { fluorescence: 'Fluorescence (EEM)', absorbance: 'Absorbance' };
const KERNEL_WORD = { auto: 'chosen from the data', se: 'squared exponential', matern52: 'Matern 5/2', matern32: 'Matern 3/2', exp: 'exponential' };
/** The kernel, the length-scales and the number of functions of the request in words (1.2.0). */
function basisWords(b, absorbance) {
  const one = (what, k, l, n, ls, e) => `${what}: kernel ${KERNEL_WORD[b[k] || 'auto']}, length-scales ${b[l] === 'given' ? ls.map((x) => b[x]).join(' × ') + ' nm' : 'fitted'}, `
    + (b[n] === null || b[n] === undefined ? `functions by the rule (at most ${Number((100 * (1 - Number(b[e]))).toPrecision(3))} % left out)` : `${b[n]} functions`);
  const out = [one('EEM', 'kernel', 'lengths', 'n_basis', ['em_lengthscale', 'ex_lengthscale'], 'energy')];
  if (absorbance) out.push(one('absorbance', 'abs_kernel', 'abs_lengths', 'n_basis_abs', ['abs_lengthscale'], 'energy_abs'));
  return out.join('; ');
}
const word = (list, v) => ((list.find((o) => o.value === v) || {}).label || v);
/** How the points of a measurement are taken, in words (1.3.0; `steps` = the spacings of a model of an earlier version). */
function pointsWords(x, which) {
  const p = x.points || {}, m = p[which], share = `${Number((100 * Number(p[which + '_share'])).toPrecision(3))} %`;
  if (m === 'steps') return which === 'eem' ? `a point every ${x.grid.em_step} × ${x.grid.ex_step} nm` : `a wavelength every ${x.grid.abs_step} nm`;
  return { auto: 'the points taken automatically', all: 'all the data', even: `${share} of the points, evenly spread`, adaptive: `${share} of the points, closer where the samples bend` }[m] || m;
}
export const PlusCheckCard = {
  name: 'PlusCheckCard',
  components: { Icon, Callout, PlusStat, PlusBasisTable },
  setup() {
    const { fresh, ans } = useCheck();
    const s = computed(() => P.set);
    const issues = computed(() => ctx.allIssues());
    const labels = computed(() => (ans.value && ans.value.covariates ? ans.value.covariates.labels : []));
    // the time of a fit (rough): the calibration of POST /check with the classes and sampler of the settings (PlusPoints.js)
    const time = computed(() => (fresh.value && ans.value && ans.value.cost ? timeWords(ans.value.cost, ans.value.n_samples, (ans.value.modes || []).reduce((t, m) => t + m.n_points, 0)) : null));
    const rows = computed(() => {
      const x = s.value, d = P.defaults || {};
      const pr = (d.presets || {})[x.preset];
      const sampling = x.custom ? `${x.chains} chains of ${x.warmup} warm-up and ${x.draws} kept iterations` : `${word(PRESETS, x.preset)}${pr ? ` (${pr.chains} chains of ${pr.warmup} + ${pr.draws})` : ''}`;
      const meas = ['the EEMs'];
      if (x.absorbance) meas.push(x.partial ? 'the absorbance spectra (samples without one kept)' : 'the absorbance spectra');
      const cats = Object.keys(x.categories || {});
      const dom = [x.emRange ? `emission ${x.em_lo} to ${x.em_hi} nm` : 'the whole emission', x.exRange ? `excitation ${x.ex_lo} to ${x.ex_hi} nm` : 'the whole excitation',
        pointsWords(x, 'eem'), ...(x.absorbance ? [`absorbance: ${pointsWords(x, 'abs')}`] : [])];
      const bfp = x.kind === 'bfp' ? [x.absorbance ? (x.link === 'kasha' ? 'excitation linked to the absorbance' : 'free excitation') : '', x.slack ? 'slack' : '', x.deviation ? 'deviation h' : ''].filter(Boolean) : [];
      return [
        { step: 1, what: 'Measurements', value: listWords(meas) },
        { step: 1, what: 'Covariates', value: x.covariates.length || cats.length ? listWords([...(labels.value.length ? labels.value : x.covariates), ...(labels.value.length ? [] : cats)]) : 'none' },
        { step: 2, what: 'Domain', value: dom.join(', ') },
        { step: 3, what: 'Basis of the EEM', value: x.eem_basis === 'tensor' ? 'tensor product' : 'Gaussian process on the grid' },
        { step: 3, what: 'Kernels and length-scales', value: basisWords(x.basis || {}, x.absorbance) },
        { step: 4, what: 'Model', value: `${word(KINDS, x.kind)}, ${plural(x.K, 'class', 'classes')}${x.absorbance && x.n_dark ? ` and ${x.n_dark} dark` : ''}${bfp.length ? `; ${bfp.join(', ')}` : ''}` },
        { step: 4, what: 'Measurement error', value: word(NOISES, x.noise) },
        { step: 4, what: 'Sampling', value: `${sampling}; leave-one-out ${x.loo ? 'on' : 'off'}` },
        ...(time.value ? [{ step: 2, what: 'A fit may take', value: time.value.text, level: time.value.level }] : []),
      ];
    });
    return { P, fresh, ans, issues, rows, labels, goStep, MODE_NICE, nTxt, pct, num, plural };
  },
  template: `
  <div class="card flat" data-mblfplus-check>
    <div class="card-head"><h3><Icon name="clipboard-notes" size="16"/> What will be fitted</h3></div>
    <div class="card-body col gap-8">
      <Callout kind="warning" v-for="i in issues.slice(0, 3)" :key="i.message" data-mblfplus-issue>Step {{ i.step }}: {{ i.message }} <button type="button" class="btn sm quiet" @click="goStep(i.step)">Go to step {{ i.step }}</button></Callout>
      <div class="table-wrap"><table class="table mblfplus-summary" data-mblfplus-summary>
        <tbody><tr v-for="r in rows" :key="r.what"><th>{{ r.what }}</th><td :class="r.level === 'critical' ? 'bad' : r.level === 'warning' ? 'warn' : ''" :data-mblfplus-row="r.what">{{ r.value }}</td><td class="num"><button type="button" class="btn sm quiet" :data-mblfplus-change="r.step" :title="'Change it in step ' + r.step" @click="goStep(r.step)">Step {{ r.step }}</button></td></tr></tbody>
      </table></div>
      <template v-if="ans">
        <div class="fp-stats">
          <PlusStat label="Samples used" :value="nTxt(ans.n_samples)" :sub="ans.dropped.length ? plural(ans.dropped.length, 'sample') + ' left out' : 'none left out'" :level="ans.n_samples < 10 ? 'warning' : ''"/>
          <PlusStat v-for="m in ans.modes" :key="m.name" :label="MODE_NICE[m.name] || m.name" :value="nTxt(m.n_points) + ' points'" :sub="m.n_basis + ' basis functions'"/>
        </div>
        <ul class="fp-list small">
          <li v-for="nt in ans.notes" :key="nt">{{ nt }}</li>
          <li v-if="ans.dropped.length" data-mblfplus-dropped>Left out: {{ ans.dropped.slice(0, 6).map((x) => x[0] + ' (' + x[1] + ')').join('; ') }}<span v-if="ans.dropped.length > 6"> and {{ ans.dropped.length - 6 }} more</span></li>
        </ul>
      </template>
      <PlusBasisTable/>
    </div>
  </div>`,
};

// ---------------------------------------------------------------- the fit
export const PlusFitCard = {
  name: 'PlusFitCard',
  components: { Icon, Callout, Switch, JobBar, Field, NumField },
  setup() {
    const running = computed(() => jobs.fit.state.running);
    const scanning = computed(() => jobs.scan.state.running);
    const fresh = computed(() => P.check.key === currentCheckKey());
    const ans = computed(() => (fresh.value ? P.check.ans : null));
    const engineReady = computed(() => !!(P.engine && P.engine.state === 'ready'));
    const issues = computed(() => ctx.allIssues());
    const few = computed(() => !!(ans.value && ans.value.n_samples < 10));
    const why = computed(() => (running.value ? 'A model is being fitted.' : scanning.value ? 'A scan is running: wait until it is done.' : issues.value.length ? `Step ${issues.value[0].step}: ${issues.value[0].message}` : !engineReady.value ? 'The Stan engine is not ready.'
      : fresh.value && P.check.error ? 'The settings have a problem (see above).' : !ans.value ? 'The settings are being checked.' : !ans.value.ok_to_fit ? 'Too few samples can be used.'
        : few.value && !P.set.allow_few ? 'Fewer than 10 samples: switch on the option below to fit anyway.' : ''));
    const canRun = computed(() => !why.value);
    const elapsed = computed(() => fmtDuration(jobs.fit.state.elapsed));
    return { P, running, why, canRun, few, jobs, elapsed, run: () => runFit(), cancelFit };
  },
  template: `
  <div class="card flat" data-mblfplus-fit>
    <div class="card-head"><h3><Icon name="play" size="16"/> Fit</h3></div>
    <div class="card-body col gap-8">
      <div class="mblfplus-fields">
        <Field label="Random seed" help="The same seed and the same settings give the same chains."><NumField v-model="P.set.seed" :min="0" small data-mblfplus-seed/></Field>
        <Field label="Title of the result" help="The name of the model in the bar above and in the files it writes. Empty: made from the settings."><input class="input sm" v-model="P.set.title" placeholder="(made from the settings)" data-mblfplus-title/></Field>
      </div>
      <p class="fp-note">A fit samples the posterior of every class, score and noise parameter with Stan. It takes minutes with the quick look and can take hours with the thorough setting on many samples; the page can be left meanwhile. Cancel stops the sampler and saves nothing.</p>
      <Switch v-if="few || P.set.allow_few" v-model="P.set.allow_few" label="Fit on fewer than 10 samples anyway" data-mblfplus-allow-few/>
      <Callout kind="critical" v-if="P.fitError" data-mblfplus-fit-error>{{ P.fitError }}</Callout>
      <div class="row wrap">
        <button type="button" class="btn primary" data-mblfplus-run :disabled="!canRun" :title="why" @click="run"><Icon name="play" size="16"/>Fit the model</button>
        <button type="button" class="btn danger" v-if="running" data-mblfplus-cancel @click="cancelFit"><Icon name="stop-circle" size="16"/>Cancel the fit</button>
        <span class="muted xs" v-if="why && !running" data-mblfplus-why>{{ why }}</span>
      </div>
      <JobBar :job="jobs.fit" label="Fitting the model"/>
    </div>
  </div>`,
};

export const PlusStepFit = {
  name: 'PlusStepFit',
  components: { FpcaFrame, FpcaExplain, PlusEngineCard, PlusCheckCard, PlusFitCard },
  setup() {
    return { DOES: 'Samples the posterior of the model chosen in steps 1 to 4 with Stan: several chains of warm-up and kept iterations, then the checks of convergence and, when asked, the leave-one-out. The result is stored with the project and opens in step 6.',
      CHECK: 'That the summary says what you mean to fit (each row has a button back to its step), that the basis resolves the data, and that the Stan engine is ready. The first fit of each model compiles it, about a minute.' };
  },
  template: `
  <FpcaFrame :n="5" next-label="Results">
    <FpcaExplain :does="DOES" :check="CHECK"/>
    <div class="fp-two fp-two-ctl">
      <div class="col gap-12"><PlusEngineCard/><PlusFitCard/></div>
      <div class="col gap-12"><PlusCheckCard/></div>
    </div>
  </FpcaFrame>`,
};
