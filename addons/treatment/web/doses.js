// Dose series (add-on "Treatment"): the fraction of every read-out that remains against the dose of carbon, the dose for a stated removal, and the apparent isotherm.
import { computed, onMounted, onActivated, watch } from 'vue';
import { Icon } from '/static/js/icons.js';
import { store } from '/static/js/store.js';
import { go } from '/static/js/router.js';
import { get, post } from '/static/js/api.js';
import { debounce, loadCss } from '/static/js/util.js';
import { useJob } from '/static/js/jobs.js';
import { loadCatalogue } from '/static/js/variables.js';
import { tokens, themeState, withAlpha } from '/static/js/theme.js';
import { ChartCard, PlotlyChart } from '/static/js/plot.js';
import { Field, Seg, Callout, Switch, NumField } from '/static/js/components/Common.js';
import { VarSelect } from '/static/js/components/VarSelect.js';
import { JobBar } from '/static/js/components/JobBar.js';
import { ResultBar } from '/static/js/components/ResultBar.js';
import { plural } from '/addon-web/common/web/words.js';
import { S, BASE, loadChoices, loadLevels, pc, range, n3, pText, ReadoutPicker, Limits, Downloads } from './components/Shared.js';

loadCss('/static/css/page-fpca.css');
loadCss(new URL('./css/treatment.css', import.meta.url).pathname);
const job = useJob();
const CSS_DASH = ['solid', 'dash', 'dot', 'dashdot'];

export default {
  name: 'DosesPage',
  components: { Icon, ChartCard, PlotlyChart, Field, Seg, Callout, Switch, NumField, VarSelect, JobBar, ResultBar, ReadoutPicker, Limits, Downloads },
  setup() {
    const D = S.doses;
    const body = () => ({ dose: D.dose, unit: D.unit, reference: D.refKey && D.refLevel ? { key: D.refKey, level: D.refLevel } : null, series: D.series, dilutions: !!(D.series && D.dilutions), readouts: D.readouts, model: D.model,
      removal: D.removal / 100, at: D.at, error: D.error_model, floor: D.floor, isotherm: D.isotherm });
    const ready = computed(() => !!(D.dose && (!D.refKey || D.refLevel)));
    const check = debounce(async () => {
      D.check = null; D.checkError = '';
      if (!ready.value) return;
      try { D.check = (await post(`${BASE}/doses/check`, { ...body(), readouts: null, dilutions: false }, { quiet: true })).series; } catch (e) { D.checkError = e.message; }
    }, 200);
    watch(() => D.refKey, async () => { D.levels = await loadLevels(D.refKey); if (!D.levels.some((l) => l.value === D.refLevel)) D.refLevel = null; });
    watch(() => [D.dose, D.refKey, D.refLevel, D.series], check);
    async function load() {
      D.error = '';
      if (!D.rid) { D.data = null; return; }
      try { const d = await get(`${BASE}/doses/${D.rid}`, null, { quiet: true }); if (d.result.id === D.rid) { D.data = d; if (D.shown >= d.payload.series.length) D.shown = 0; if (D.iso >= d.payload.columns.length) D.iso = 0; } } catch (e) { D.data = null; D.error = e.message; }
    }
    watch(() => D.rid, load, { immediate: true });
    const refresh = () => { loadChoices(); loadCatalogue(); check(); };
    onMounted(refresh); onActivated(refresh);
    watch(() => [store.samplesRev, store.project && store.project.n_results], debounce(refresh, 300));
    async function run() { const r = await job.run(`${BASE}/doses`, body()); if (r) { if (D.rid === r.rid) load(); else D.rid = r.rid; } }
    async function recompute(cur) { const r = await job.run(`${BASE}/doses`, { ...cur.params, title: cur.title, replace: cur.id }); if (r) load(); }

    // ---- the result
    const pl = computed(() => (D.data ? D.data.payload : null));
    const ser = computed(() => (pl.value ? pl.value.series[D.shown] : null));
    const unit = computed(() => (pl.value ? pl.value.dose.unit : ''));
    const list = (a) => Array.from(a || []);
    const traces = computed(() => {
      const s = ser.value; if (!s) return [];
      themeState.version;                                                  // eslint-disable-line no-unused-expressions
      const t = tokens(), out = [], band = s.readouts.length <= 4, low = Math.min(...list(s.dose).filter((d) => d > 0)) / 3;
      const X = (d) => (D.log && d <= 0 ? low : d);
      s.readouts.forEach((r, j) => {
        const c = t.series[j % 8], G = r.band && list(r.band.dose), on = G && G.map((d) => !D.log || d > 0);          // (a logarithmic axis has no place for the dose 0: the curve starts above it)
        const b = G && { dose: G.filter((_, i) => on[i]), value: list(r.band.value).filter((_, i) => on[i]), lo: list(r.band.lo).filter((_, i) => on[i]), hi: list(r.band.hi).filter((_, i) => on[i]) };
        if (b && band) { const x = b.dose; out.push({ type: 'scatter', mode: 'lines', x: [...x, ...x.slice().reverse()], y: [...b.hi, ...b.lo.slice().reverse()].map((v) => 100 * v), fill: 'toself', fillcolor: withAlpha(c, 0.14), line: { width: 0 }, hoverinfo: 'skip', showlegend: false, legendgroup: r.key, name: `${r.label}: 95 % band` }); }
        if (b) out.push({ type: 'scatter', mode: 'lines', name: `${r.label}: curve`, legendgroup: r.key, showlegend: false, x: b.dose, y: b.value.map((v) => 100 * v), line: { color: c, width: 2, dash: CSS_DASH[Math.floor(j / 8) % 4] }, hoverinfo: 'skip' });
        if (r.fraction) out.push({ type: 'scatter', mode: 'markers', name: r.label, legendgroup: r.key, x: list(s.dose).map(X), y: list(r.fraction).map((v) => (v === null ? null : 100 * v)), text: s.ids, marker: { color: c, size: 7, symbol: ['circle', 'square', 'diamond', 'triangle-up'][j % 4] }, hovertemplate: `${r.label} · %{text}: %{y:.1f} % remains<extra></extra>` });
      });
      return out;
    });
    const layout = computed(() => ({ xaxis: { title: { text: `dose (${unit.value})${D.log ? ', logarithmic; the bottles without carbon are drawn at the left end' : ''}` }, type: D.log ? 'log' : 'linear' }, yaxis: { title: { text: 'signal that remains (%)' }, rangemode: 'tozero' }, showlegend: true, legend: { orientation: 'h', yanchor: 'bottom', y: 1.02 },
      shapes: pl.value ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 100 * (1 - pl.value.removal), y1: 100 * (1 - pl.value.removal), line: { color: tokens().muted || '#888', width: 1, dash: 'dot' } }] : [] }));
    const table = computed(() => (ser.value ? { columns: ['read-out', 'sample', `dose (${unit.value})`, 'signal', 'fraction remaining'], rows: ser.value.readouts.flatMap((r) => ser.value.ids.map((id, k) => [r.label, id, ser.value.dose[k], r.signal[k], r.fraction ? r.fraction[k] : null])) } : null));
    function doseText(q) {
      if (!q) return '–';
      if (q.value === null) return 'not reached';
      return `${n3(q.value)}${q.beyond ? ' (beyond the doses tried)' : q.below ? ' (below the lowest dose)' : ''}`;
    }
    const doseRange = (q) => (!q || (q.lo === null && q.hi === null) ? '–' : q.lo === null ? `up to ${n3(q.hi)}` : q.hi === null ? `more than ${n3(q.lo)}` : `${n3(q.lo)} to ${n3(q.hi)}`);
    const flagged = computed(() => (ser.value ? ser.value.readouts.filter((r) => r.flags.length || r.problem) : []));
    const curveCaveats = computed(() => (pl.value ? pl.value.caveats.filter((c) => ['surrogate-dose', 'removal-weighted-mean'].includes(c.id) && !c.subject) : []));

    // ---- the apparent isotherm of one read-out
    const isoR = computed(() => (ser.value ? ser.value.readouts[D.iso] : null));
    const iso = computed(() => (isoR.value && isoR.value.iso && !isoR.value.iso.problem ? isoR.value.iso : null));
    const isoTraces = computed(() => {
      const i = iso.value; if (!i || !i.loglog) return [];
      themeState.version;                                                  // eslint-disable-line no-unused-expressions
      const t = tokens(), L = i.loglog, x = list(L.signal), out = [];
      out.push({ type: 'scatter', mode: 'markers', name: 'Bottles', x, y: list(L.loading), text: list(L.dose).map((d, k) => `${n3(d)} ${unit.value}, removal ${pc(L.removal[k])}`), hovertemplate: '%{text}<extra></extra>', marker: { size: 8, color: t.series[0] } });
      out.push({ type: 'scatter', mode: 'lines', name: 'Apparent isotherm, fitted against the dose', x: list(i.line.signal), y: list(i.line.loading), line: { color: t.text, width: 2 }, hoverinfo: 'skip' });
      if (L.slope !== null && x.length) { const e = [Math.min(...x), Math.max(...x)]; out.push({ type: 'scatter', mode: 'lines', name: 'Usual log-log line', x: e, y: e.map((v) => 10 ** (L.intercept + L.slope * Math.log10(v))), line: { color: t.series[1], width: 2, dash: 'dash' }, hoverinfo: 'skip' }); }
      return out;
    });
    const isoTitle = computed(() => (iso.value ? `Apparent isotherm of ${isoR.value.label}${ser.value.name ? ' · ' + ser.value.name : ''} (S₀ ${n3(iso.value.s0)}, doses ${n3(iso.value.doses[0])} to ${n3(iso.value.doses[1])} ${unit.value}, removal ${pc(iso.value.removals[0])} to ${pc(iso.value.removals[1])})` : ''));
    const isoLayout = computed(() => ({ xaxis: { type: 'log', title: { text: 'signal left in the water, S' } }, yaxis: { type: 'log', title: { text: `signal taken up per dose, (S₀ − S) / D` } }, showlegend: true, legend: { orientation: 'h', yanchor: 'bottom', y: 1.02 } }));
    const isoCaveats = computed(() => (pl.value && isoR.value ? [...pl.value.caveats.filter((c) => c.id.startsWith('iso-')), ...isoR.value.flags.filter((c) => c.id.startsWith('iso-'))] : []));
    const biasText = computed(() => {
      const i = iso.value; if (!i || !i.bias) return '';
      const b = i.bias, off = Math.abs(b.median - b.true), wide = b.hi - b.lo;
      return `For bottles that follow the fitted isotherm exactly, with the scatter found here, the usual line gives a slope of ${b.median.toFixed(2)} on average (90 % of the simulations: ${b.lo.toFixed(2)} to ${b.hi.toFixed(2)}) where the true one is ${b.true.toFixed(2)}.`.replace(/-/g, '−')
        + (off > 0.15 * Math.max(b.true, 0.2) || wide > 0.5 ? ' Do not read the slope of the usual line here.' : '');
    });
    const mRange = (i) => (i.m_lo === null && i.m_hi === null ? 'open on both sides' : i.m_lo === null ? `up to ${i.m_hi.toFixed(2)}` : i.m_hi === null ? `more than ${i.m_lo.toFixed(2)}` : `${i.m_lo.toFixed(2)} to ${i.m_hi.toFixed(2)}`);
    return { S, D, job, ready, run, recompute, pl, ser, unit, traces, layout, table, doseText, doseRange, flagged, curveCaveats, isoR, iso, isoTraces, isoTitle, isoLayout, isoCaveats, biasText, mRange, pc, range, n3, pText, plural, go };
  },
  template: `
  <div class="tr-page" data-tr-page="doses" :data-busy="job.state.running ? '1' : '0'">
    <div class="page-head"><div><h1 class="h1">Dose series (add-on) <span class="fp-exp">add-on</span></h1>
      <p class="lead">Bottles of one water with rising doses of activated carbon: how much of every signal remains at each dose, and the dose that takes away the part you state.</p></div>
      <div class="row"><button type="button" class="btn quiet sm" data-tr-howto @click="go('/help', { tab: 'addon:treatment:treatment', topic: 'doses' })"><Icon name="question-circle" size="16"/>How to read this</button></div></div>
    <ResultBar kind="treatment-doses" v-model="D.rid" noun="dose series" @recompute="recompute"/>
    <JobBar v-if="job.state.running" :job="job" label="Computing the dose series"/>
    <Callout kind="critical" v-if="S.choicesError">{{ S.choicesError }}</Callout>

    <div class="tr-two">
      <div class="card"><div class="card-head"><h3>The bottles</h3></div><div class="card-body col gap-12">
        <div class="row wrap" style="gap:12px;align-items:flex-end"><Field label="Variable of the dose" style="flex:1;min-width:200px" help="A number: the dose of carbon of every bottle. Samples without a dose are left out."><VarSelect v-model="D.dose" small :kinds="['numeric']" placeholder="Choose a variable …" data-tr-dose/></Field>
          <Field label="Unit"><input class="input sm" style="width:90px" v-model="D.unit" maxlength="30" data-tr-unit/></Field></div>
        <Field label="Bottles without carbon" help="By default they are the bottles with a dose of 0. If they have no dose in your table, choose the variable and the value that mark them."><VarSelect v-model="D.refKey" small none-label="Those with a dose of 0" data-tr-ref/></Field>
        <Field v-if="D.refKey" label="Value of the bottles without carbon"><select class="select sm" v-model="D.refLevel" data-tr-reflevel><option :value="null" disabled>Choose …</option><option v-for="l in D.levels" :key="l.value" :value="l.value">{{ l.value }} ({{ l.n }})</option></select></Field>
        <Field label="One series per" help="Several waters, carbons, contact times or dilutions: one curve for each value of this variable. A bottle without carbon that has no value here serves every series."><VarSelect v-model="D.series" small none-label="Nothing (all bottles are one series)" data-tr-series/></Field>
        <Switch v-if="D.series" v-model="D.dilutions" label="The series are dilutions of one water: compare them" data-tr-dilutions/>
        <ul class="small tr-series" v-if="D.check" data-tr-check><li v-for="s in D.check" :key="s.name"><b v-if="s.name">{{ s.name }}: </b>{{ plural(s.n, 'bottle') }}, {{ plural(s.doses.length, 'dose') }} above zero, {{ s.n_zero }} without carbon<span v-if="!s.n_zero" class="tr-warn"> (the starting signal must then be read from the curve)</span></li></ul>
        <p class="small" style="margin:0;color:var(--st-critical-ink)" v-if="D.checkError" role="alert">{{ D.checkError }}</p>
      </div></div>
      <div class="card"><div class="card-head"><h3>The read-outs and the fit</h3></div><div class="card-body col gap-12">
        <ReadoutPicker :page="D"/>
        <div class="row wrap" style="gap:12px 18px;align-items:flex-end">
          <Field label="Removal to reach"><NumField v-model="D.removal" :min="1" :max="99" unit="%" small data-tr-removal/></Field>
          <Field label="Removal at the dose" help="Optional: the removal at one dose, with its interval."><NumField v-model="D.at" :min="0" nullable small :unit="D.unit" placeholder="none" data-tr-at/></Field>
          <Field label="Errors" help="In proportion to the signal: a bottle with little left counts as much as a full one. Of one size: use it when the signal left is close to the noise."><Seg v-model="D.error_model" small :options="[{ value: 'relative', label: 'In proportion' }, { value: 'constant', label: 'Of one size' }]"/></Field>
          <Field label="Part that stays at any dose" help="Estimated: the curve may end above zero. None: it goes to zero; it needs fewer bottles."><Seg v-model="D.floor" small :options="[{ value: 'free', label: 'Estimated' }, { value: 'zero', label: 'None' }]"/></Field></div>
        <Switch v-model="D.isotherm" label="Add the apparent isotherm (Freundlich)" data-tr-isotherm/>
        <div><button type="button" class="btn primary" :disabled="!ready || !D.readouts.length || job.state.running" @click="run" data-tr-run><Icon name="play" size="16"/>Compute the dose series</button></div>
      </div></div>
    </div>
    <Callout kind="critical" v-if="job.state.error || D.error" data-tr-error>{{ job.state.error || D.error }}</Callout>

    <div class="col gap-12" v-if="pl && ser" data-tr-result>
      <div class="row wrap" v-if="pl.series.length > 1"><span class="small muted">{{ pl.series_by.label }}</span><button v-for="(s, i) in pl.series" :key="s.name" type="button" class="chip" :class="{ on: i === D.shown }" :data-tr-show="i" @click="D.shown = i">{{ s.name }}</button></div>
      <ChartCard :title="'Signal that remains against the dose' + (ser.name ? ' · ' + ser.name : '')" :data="traces" :table="table" filename="dose-series" :caveats="curveCaveats" help="A point is a bottle, the line the fitted curve, the shaded band its 95 % interval (drawn for up to four read-outs). 100 % is the fitted signal without carbon. The dotted line marks the removal you stated.">
        <template #actions><Switch v-model="D.log" label="Logarithmic dose"/></template><PlotlyChart :data="traces" :layout="layout" :height="420"/></ChartCard>
      <div class="card"><div class="card-head"><h3>Dose for a removal of {{ pc(pl.removal) }}</h3></div><div class="table-wrap"><table class="table" data-tr-doses><thead><tr><th>Read-out</th><th class="num">Dose ({{ unit }})</th><th>95 % interval</th><template v-if="pl.at"><th class="num">Removal at {{ n3(pl.at) }} {{ unit }}</th><th>95 % interval</th></template><th class="num" v-if="pl.floor === 'free'">Stays at any dose</th><th class="num">Scatter</th></tr></thead>
        <tbody><tr v-for="r in ser.readouts" :key="r.key"><td><b>{{ r.label }}</b></td><template v-if="r.fit"><td class="num">{{ doseText(r.target) }}</td><td>{{ doseRange(r.target) }}</td><template v-if="pl.at"><td class="num">{{ pc(r.at.removal) }}</td><td>{{ range(r.at.lo, r.at.hi) }}</td></template><td class="num" v-if="pl.floor === 'free'">{{ pc(r.fit.floor) }}</td><td class="num">{{ pc(r.fit.sigma, 1) }}</td></template><td v-else colspan="6" class="muted">{{ r.problem }}</td></tr></tbody></table></div></div>
      <Callout kind="warning" v-for="r in flagged.filter((x) => x.flags.some((f) => !f.id.startsWith('iso-')))" :key="r.key"><b>{{ r.label }}. </b><span v-for="f in r.flags.filter((x) => !x.id.startsWith('iso-'))" :key="f.id">{{ f.text }} </span></Callout>

      <template v-if="pl.isotherm">
        <div class="row wrap"><span class="small muted">Apparent isotherm of</span><button v-for="(c, i) in pl.columns" :key="c.key" type="button" class="chip" :class="{ on: i === D.iso }" :data-tr-iso="i" @click="D.iso = i">{{ c.label }}</button></div>
        <template v-if="iso">
          <ChartCard :title="isoTitle" :data="isoTraces" :filename="'apparent-isotherm-' + isoR.label" :caveats="isoCaveats" help="The full line is fitted to the signal against the dose, which is known. The dashed line is the usual one, drawn through the logarithms of the points."><PlotlyChart :data="isoTraces" :layout="isoLayout" :height="380"/></ChartCard>
          <div class="card"><div class="card-head"><h3>Apparent parameters of {{ isoR.label }}</h3></div><div class="table-wrap"><table class="table" data-tr-iso-table><thead><tr><th>Fit</th><th class="num">Exponent 1/n</th><th>95 % interval</th><th>Other numbers</th></tr></thead><tbody>
            <tr><td><b>Against the dose</b></td><td class="num">{{ iso.m.toFixed(2) }}</td><td>{{ mRange(iso) }}</td><td class="tr-wrap">K {{ n3(iso.K) }} in the units of this read-out; loading at S₀ {{ n3(iso.kappa) }} of S₀ per {{ unit }}</td></tr>
            <tr v-if="iso.with_floor"><td><b>With a part that does not adsorb</b></td><td class="num">{{ iso.with_floor.m.toFixed(2) }}</td><td>{{ mRange(iso.with_floor) }}</td><td>{{ pc(iso.with_floor.floor) }} does not adsorb (p {{ pText(iso.p_floor) }} against none)</td></tr>
            <tr v-if="iso.loglog && iso.loglog.slope !== null"><td><b>Usual log-log line</b></td><td class="num">{{ iso.loglog.slope.toFixed(2).replace('-', '−') }}</td><td class="muted">not given</td><td>R² {{ iso.loglog.r2.toFixed(3) }}, {{ plural(iso.loglog.n, 'bottle') }}<template v-if="iso.loglog.n_lost">, {{ iso.loglog.n_lost }} could not be drawn</template></td></tr></tbody></table></div>
            <div class="card-body" v-if="biasText"><p class="small" style="margin:0" data-tr-bias>{{ biasText }}</p></div></div>
        </template>
        <Callout kind="info" v-else-if="isoR">{{ isoR.iso ? isoR.iso.problem : isoR.problem }}</Callout>
      </template>

      <div class="card" v-if="pl.dilutions" data-tr-dilution-result><div class="card-head"><h3>One water at several dilutions</h3></div><div class="card-body" style="padding-bottom:0"><p class="fp-note">A single substance follows one isotherm at every dilution, and then a diluted water loses a larger or smaller part at the same dose. A read-out in which the same part remains at every dilution behaves like a mixture whose parts adsorb linearly. A small p-value speaks against the description in that column.</p>
        <Callout kind="warning" v-if="pl.dilutions.warning">{{ pl.dilutions.warning }}</Callout><Callout kind="info" v-if="pl.dilutions.problem">{{ pl.dilutions.problem }}</Callout></div>
        <div class="table-wrap" v-if="pl.dilutions.readouts.length"><table class="table"><thead><tr><th>Read-out</th><th class="num">One isotherm for all: p</th><th class="num">The same part remains: p</th><th>Exponent of each series</th></tr></thead><tbody><tr v-for="r in pl.dilutions.readouts" :key="r.label"><td><b>{{ r.label }}</b></td><template v-if="!r.problem"><td class="num">{{ pText(r.one_isotherm.p) }}</td><td class="num">{{ pText(r.same_fraction.p) }}</td><td>{{ r.exponents.map((m) => m.toFixed(2)).join(', ') }}</td></template><td v-else colspan="3" class="muted">{{ r.problem }}</td></tr></tbody></table></div></div>
      <Limits :items="pl.caveats"/>
      <div class="card"><div class="card-head"><h3>Downloads</h3></div><div class="card-body"><p class="fp-note">Every file comes with a notes file that carries the limits above. The fractions that remain are also variables of the project.</p>
        <Downloads page="doses" :rid="D.rid" :items="[{ what: 'doses', label: 'Doses and fits (CSV)' }, { what: 'bottles', label: 'Bottles (CSV)' }, { what: 'curves', label: 'Curves (CSV)' }, ...(pl.isotherm ? [{ what: 'isotherms', label: 'Apparent isotherms (CSV)' }] : [])]"/></div></div>
    </div>
  </div>`,
};
