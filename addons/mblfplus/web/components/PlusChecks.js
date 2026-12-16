// Step 8 of the page Non-negative latent classes: the checks of the open model in five tabs: Convergence (the verdict, R-hat, effective sample sizes, divergences, the
// slack and h of BFP, whether the chains agree), Leave-one-out (elpd, p_loo, Pareto k), Basis (does the basis resolve the data), Stability (the scan open in step 4:
// the same classes with other seeds, the feasible set) and Versions (what made the fit).
import { computed } from 'vue';
import { Icon } from '/static/js/icons.js';
import { Callout, Tabs } from '/static/js/components/Common.js';
import { FpcaFrame } from '/static/js/components/FpcaStepper.js';
import { fmtDuration } from '/static/js/util.js';
import { P, goStep } from './PlusState.js';
import { PlusVerdict, PlusStat, PlusGate, PlusStaleNote, num, nTxt, ivl, levelOf } from './PlusCommon.js';

const MODE_NICE = { fluorescence: 'Fluorescence (EEM)', absorbance: 'Absorbance' };
const KERNEL_NICE = { se: 'Squared exponential', matern52: 'Matern 5/2', matern32: 'Matern 3/2', exp: 'Exponential' };
const STATUS = { good: 'good', warning: 'warning', critical: 'critical', unknown: 'info' };
const STATUS_WORD = { good: 'Good', warning: 'Look', critical: 'Problem', unknown: 'Note' };

const PlusChecksTabs = {
  name: 'PlusChecksTabs',
  components: { Icon, Tabs, PlusVerdict, Callout, PlusStat },
  setup() {
    const p = computed(() => P.res.p);
    const d = computed(() => p.value.diagnostics);
    const fin = (x) => x !== null && x !== undefined && Number.isFinite(x);
    const rows = computed(() => {
      const x = d.value;
      return [
        { label: 'Largest R-hat', value: num(x.max_rhat, 4), bad: fin(x.max_rhat) && x.max_rhat > 1.01, goal: 'at most 1.01' },
        { label: 'Smallest bulk effective sample size', value: num(x.min_ess_bulk, 3), bad: fin(x.min_ess_bulk) && x.min_ess_bulk < 100, goal: 'at least 100 (400 for final results)' },
        { label: 'Smallest tail effective sample size', value: num(x.min_ess_tail, 3), bad: fin(x.min_ess_tail) && x.min_ess_tail < 100, goal: 'at least 100 (400 for final results)' },
        { label: 'Divergent transitions', value: nTxt(x.n_divergent), bad: x.n_divergent > 0, goal: 'none' },
        { label: 'Iterations at the largest tree depth', value: nTxt(x.n_max_treedepth), bad: x.n_max_treedepth > 0.1 * (x.n_chains || 1) * (x.n_retained || 1), goal: 'few' },
        { label: 'Smallest E-BFMI', value: num(x.min_ebfmi, 3), bad: fin(x.min_ebfmi) && x.min_ebfmi < 0.3, goal: 'at least 0.3' },
        { label: 'Chains, and draws kept per chain', value: `${x.n_chains} × ${nTxt(x.n_retained)}`, bad: false, goal: '' },
      ];
    });
    const seconds = computed(() => (Number.isFinite(p.value.seconds) ? fmtDuration(p.value.seconds) : '–'));
    const sampler = computed(() => p.value.sampler || {});
    const nBasis = (a) => { if (a.n_basis !== undefined) return a.n_basis; const g = (p.value.grid || []).find((x) => x.name === a.name); return g ? g.n_basis : '–'; };
    const versions = computed(() => Object.entries(p.value.versions || {}).filter(([, v]) => v !== '' && v !== null && v !== undefined));
    const VNAMES = { addon: 'add-on mblfplus', fluoviz: 'FluoViz', mblfplus: 'package mblfplus', bfp: 'package bfp', cmdstan: 'CmdStan', cmdstanpy: 'cmdstanpy', numpy: 'numpy', python: 'Python (engine)', seed: 'seed' };
    const dev = computed(() => p.value.deviation || null);
    const slack = computed(() => p.value.classes.filter((c) => c.sigma_r));
    const fmtS = (x) => (Number.isFinite(x) ? fmtDuration(x) : '–');
    const TABS = computed(() => [
      { id: 'convergence', label: 'Convergence', icon: 'check-circle', dot: d.value.verdict.level !== 'ok' || !!(p.value.chains && !p.value.chains.agree) },
      { id: 'loo', label: 'Leave-one-out', icon: 'chart-line', dot: !!(p.value.loo && p.value.loo.n_bad) },
      { id: 'basis', label: 'Basis', icon: 'layer-group', dot: (p.value.adequacy || []).some((a) => a.informative && !a.adequate) },
      { id: 'stability', label: 'Stability', icon: 'sync' },
      { id: 'versions', label: 'Versions', icon: 'info-circle' }]);
    const scan = computed(() => (P.scan.res && P.scan.res.p ? P.scan.res.p : null));
    const scanChecks = computed(() => (scan.value ? scan.value.checks : null));
    const mine = computed(() => (scan.value ? scan.value.rows.find((r) => r.kind === p.value.model.kind && r.K === p.value.model.K) || null : null));
    const toScan = () => goStep(4);
    return { P, p, d, rows, seconds, sampler, nBasis, versions, VNAMES, dev, slack, levelOf, num, nTxt, ivl, MODE_NICE, KERNEL_NICE, fmtS, TABS, scan, scanChecks, mine, toScan, STATUS, STATUS_WORD };
  },
  template: `
  <div class="col gap-12" data-mblfplus-checks>
    <Tabs v-model="P.tab8" :tabs="TABS" data-mblfplus-check-tabs/>
    <div class="col gap-12" v-if="P.tab8 === 'convergence'" data-mblfplus-check-convergence>
      <p class="fp-note">Stan runs several chains from different starting points. When they have converged they describe the same posterior: R-hat near 1, enough effective draws, no divergent transitions. A model that fails these checks should not be interpreted: fit it again with a longer sampling (step 4) or a higher target acceptance rate.</p>
      <PlusVerdict :level="levelOf(d.verdict.level)" title="Convergence.">{{ d.verdict.text }}</PlusVerdict>
      <ul class="fp-list small" v-if="d.verdict.items.length" data-mblfplus-verdict-items><li v-for="t in d.verdict.items" :key="t">{{ t }}</li></ul>
      <div class="table-wrap"><table class="table" data-mblfplus-diagnostics>
        <thead><tr><th>Check</th><th>Value</th><th>Wanted</th></tr></thead>
        <tbody><tr v-for="r in rows" :key="r.label"><td>{{ r.label }}</td><td :class="r.bad ? 'bad' : ''">{{ r.value }}</td><td class="muted">{{ r.goal }}</td></tr></tbody>
      </table></div>
      <p class="small muted">Sampled with {{ sampler.chains }} chains of {{ sampler.warmup }} warm-up and {{ sampler.draws }} kept iterations (target acceptance rate {{ sampler.adapt_delta }}, largest tree depth {{ sampler.max_treedepth }}) in {{ seconds }}<template v-if="sampler.keep">; {{ sampler.keep }} draws at most were kept for the summaries (the checks use all of them)</template>.</p>
      <template v-if="slack.length || dev">
        <h3 class="fp-h3">The slack and the deviation h (BFP)</h3>
        <div class="table-wrap"><table class="table" data-mblfplus-bfp-checks>
          <thead><tr><th>Quantity</th><th>Posterior median (90 % interval)</th><th>Prior scale (half-normal)</th></tr></thead>
          <tbody>
            <tr v-for="c in slack" :key="c.k"><td>Scale of the slack σr, {{ c.name.toLowerCase() }}</td><td>{{ ivl(c.sigma_r, 3) }}</td><td>{{ num(c.sigma_r.prior_scale, 3) }}</td></tr>
            <tr v-if="dev" data-mblfplus-sigma-h><td>Scale of the deviation h (all classes)</td><td>{{ ivl(dev.sigma_h, 3) }}</td><td>{{ num(dev.scale, 3) }}</td></tr>
            <template v-if="dev"><tr v-for="c in dev.classes" :key="'h' + c.k"><td>Size of h (root mean square), class {{ c.k + 1 }}</td><td>{{ ivl(c.rms, 3) }}</td><td>–</td></tr></template>
          </tbody>
        </table></div>
      </template>
      <h3 class="fp-h3">Do the chains agree?</h3>
      <PlusVerdict v-if="p.chains" :level="p.chains.agree ? 'good' : 'critical'" title="Chains." data-mblfplus-chains-agree>{{ p.chains.text }} The mean shape of every class is computed chain by chain, after the classes are aligned across draws, and compared by its congruence (1 = the same shape).</PlusVerdict>
    </div>
    <div class="col gap-12" v-else-if="P.tab8 === 'loo'" data-mblfplus-check-loo>
      <p class="fp-note">The leave-one-out says how well the model predicts each sample when that sample is held out (PSIS-LOO). The samples it finds most surprising are listed in the tab Samples of step 6; the scan of step 4 compares models by it.</p>
      <template v-if="p.loo && !p.loo.error">
        <div class="fp-stats" data-mblfplus-loo-stats>
          <PlusStat label="elpd (leave-one-out)" :value="num(p.loo.elpd, 5)" :sub="'± ' + num(p.loo.se, 3) + ' (standard error); higher is better'" help="The expected log predictive density of the samples, each held out whole (PSIS-LOO), summed over the samples. Compare it only between models of the same samples and settings of the data: the scan of step 4 does that."/>
          <PlusStat label="p_loo" :value="num(p.loo.p_loo, 3)" sub="effective number of parameters" help="The difference between the in-sample and the held-out fit: how much the model adapts to the samples it was fitted to."/>
          <PlusStat label="Samples with Pareto k above 0.7" :value="nTxt(p.loo.n_bad)" :sub="'of ' + nTxt(p.loo.pareto_k.length) + '; largest k ' + num(p.loo.k_max, 2)" :level="p.loo.n_bad ? 'warning' : ''" help="Above 0.7 the leave-one-out of a sample is unreliable: the model changes noticeably without it." data-mblfplus-loo-bad/>
        </div>
        <p class="small" :class="p.loo.n_bad ? '' : 'muted'" data-mblfplus-loo-text>{{ p.loo.text }} Computed on {{ p.loo.n_draws }} posterior draws with {{ p.loo.n_importance }} importance draws per sample and draw, in {{ fmtS(p.loo.seconds) }}.</p>
      </template>
      <Callout v-else-if="p.loo && p.loo.error" kind="warning">{{ p.loo.text }}</Callout>
      <p class="small muted" v-else>The leave-one-out was not computed for this model (Compute the leave-one-out was off); the tab Samples of step 6 ranks the samples by their in-sample misfit.</p>
    </div>
    <div class="col gap-12" v-else-if="P.tab8 === 'basis'" data-mblfplus-check-basis>
      <p class="fp-note">What the basis cannot represent of the data should be noise. The residual after projecting every sample on the basis is compared with the noise the priors expect: a ratio near the expected value means the basis resolves the data; a larger one means it is too smooth for the narrowest band, and part of the signal would be read as noise.</p>
      <div class="table-wrap"><table class="table" data-mblfplus-adequacy>
        <thead><tr><th>Measurement</th><th>Residual / noise</th><th>Expected</th><th>Residual, share of the signal</th><th>Points</th><th>Basis functions</th><th>Verdict</th></tr></thead>
        <tbody><tr v-for="a in p.adequacy" :key="a.name"><td>{{ MODE_NICE[a.name] || a.name }}</td><td>{{ num(a.ratio, 3) }}</td><td>{{ num(a.expected, 3) }}</td><td>{{ num(100 * a.relative_residual, 2) }} %</td><td>{{ a.n_points ?? a.M }}</td><td>{{ nBasis(a) }}</td>
          <td :class="!a.informative ? '' : a.adequate ? 'ok' : 'warn'">{{ !a.informative ? 'no check (too little signal)' : a.adequate ? 'resolves the data' : 'too smooth' }}</td></tr></tbody>
      </table></div>
      <div class="table-wrap" v-if="(p.grid || []).some((g) => g.choice && g.choice.kernel)"><table class="table" data-mblfplus-check-kernels>
        <thead><tr><th>Measurement</th><th>Kernel</th><th>Length-scales (nm)</th><th>Functions</th><th>Prior variance left out</th></tr></thead>
        <tbody><tr v-for="g in (p.grid || []).filter((x) => x.choice && x.choice.kernel)" :key="g.name"><td>{{ MODE_NICE[g.name] || g.name }}</td>
          <td>{{ KERNEL_NICE[g.choice.kernel] || g.choice.kernel }} <span class="muted">({{ g.choice.kernel_source }})</span></td>
          <td>{{ (g.choice.lengths || []).map((x) => num(x, 3)).join(' × ') }} <span class="muted">({{ g.choice.lengths_source }})</span></td>
          <td>{{ g.n_basis }} <span class="muted">({{ (g.choice.truncation || {}).source }})</span></td><td>{{ num(100 * ((g.choice.truncation || {}).left || 0), 3) }} %</td></tr></tbody>
      </table></div>
      <Callout kind="info" v-for="n in p.notes" :key="n">{{ n }}</Callout>
    </div>
    <div class="col gap-12" v-else-if="P.tab8 === 'stability'" data-mblfplus-check-stability>
      <p class="fp-note">A class is worth reporting when it comes back with other seeds and when the data fix its shape. The scan of step 4, with Check the stability switched on, fits every model again with other seeds and measures the feasible set (how much of one class can move into another with no change in the fit).</p>
      <template v-if="scan">
        <PlusVerdict v-if="scanChecks" :level="STATUS[scanChecks.verdict.level] || 'info'" title="The scan open in step 4." data-mblfplus-stability-verdict>{{ scanChecks.verdict.text }}</PlusVerdict>
        <ul class="mblfplus-checklist" v-if="scanChecks"><li v-for="it in scanChecks.items" :key="it.id" :data-status="it.status"><span class="mblfplus-light" :class="it.status" :title="STATUS_WORD[it.status]"></span><div><b>{{ it.title }}.</b> {{ it.text }}</div></li></ul>
        <template v-if="mine && !mine.error">
          <h3 class="fp-h3">This model in the scan ({{ mine.words }})</h3>
          <ul class="fp-list small" data-mblfplus-stability-mine>
            <li v-if="mine.seeds">{{ mine.seeds.classes.map((x) => x.text).join(' ') }}</li><li v-else>The stability with other seeds was not checked in this scan.</li>
            <li v-if="mine.feasible">{{ mine.feasible.text }}</li>
            <li v-if="mine.chains">{{ mine.chains.text }}</li>
          </ul>
        </template>
        <p class="small muted" v-else>The scan open in step 4 has no fit with this model and number of classes.</p>
      </template>
      <p class="small" v-else data-mblfplus-stability-none>No scan is open. <button type="button" class="btn sm" @click="toScan"><Icon name="chart-line" size="15"/>Go to the scan (step 4)</button></p>
    </div>
    <div class="col gap-12" v-else-if="P.tab8 === 'versions'" data-mblfplus-check-versions>
      <p class="fp-note">The versions of the programs that made this fit and its seed: with the same versions, the same data and the same settings, the chains are the same.</p>
      <p class="small" v-if="versions.length" data-mblfplus-versions><span v-for="([k, v], i) in versions" :key="k">{{ VNAMES[k] || k }} {{ v }}<span v-if="i < versions.length - 1">; </span></span>.</p>
      <p class="small muted" v-if="!versions.length">This result does not record the versions.</p>
    </div>
  </div>`,
};

export const PlusStepChecks = {
  name: 'PlusStepChecks',
  components: { FpcaFrame, PlusGate, PlusStaleNote, PlusChecksTabs },
  setup() { return { P, ready: computed(() => !!(P.res && P.rid && P.resRid === P.rid)) }; },
  template: `
  <FpcaFrame :n="8">
    <PlusGate/>
    <template v-if="ready"><PlusStaleNote/><PlusChecksTabs/></template>
  </FpcaFrame>`,
};
