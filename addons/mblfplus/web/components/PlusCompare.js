// Compare with a PARAFAC result (review item 19), self-contained (:rid, :kind 'bfp' | 'mvtblf_plus'): a PARAFAC model of the project (GET /{rid}/compare lists them) or a
// pasted table of component spectra (an OpenFluor model file or the loadings CSV of the PARAFAC page), compared by POST /{rid}/compare; the pairs with the Tucker congruence and
// its 90 % interval over the posterior draws, the verdict (0.95 and above the same, 0.85 to 0.95 similar), and for BFP the OpenFluor download (export?what=openfluor).
import { reactive, onMounted, watch } from 'vue';
import { Seg } from '/static/js/components/Common.js';
import { loadCompareOptions, runCompare, exportFile } from './PlusActions.js';

const c3 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? '–' : x.toFixed(3));
const ivl = (b) => (b ? `${c3(b.median)} (${c3(b.q05)} to ${c3(b.q95)})` : '–');
const VERDICT = { same: 'the same', similar: 'similar', different: 'different' };
const SOURCES = [{ value: 'parafac', label: 'A PARAFAC model of the project' }, { value: 'table', label: 'A pasted table' }];

export const PlusCompare = {
  name: 'PlusCompare',
  components: { Seg },
  props: { rid: { type: String, required: true }, kind: { type: String, default: 'mvtblf_plus' } },
  setup(props) {
    const s = reactive({ source: 'parafac', options: null, pick: '', text: '', name: '', busy: false, error: '', out: null });
    const load = async () => {
      s.out = null; s.error = '';
      try { s.options = await loadCompareOptions(props.rid); s.pick = (s.options.parafac[0] || {}).id || ''; } catch (e) { s.error = e.message || 'The PARAFAC models could not be listed.'; }
    };
    onMounted(load);
    watch(() => props.rid, load);
    const go = async () => {
      s.busy = true; s.error = '';
      try { s.out = await runCompare(s.source === 'parafac' ? { parafac: s.pick } : { table_text: s.text, table_name: s.name }, props.rid); }
      catch (e) { s.error = e.message || 'The comparison could not be made.'; s.out = null; }
      s.busy = false;
    };
    const openfluor = () => exportFile('openfluor', 'txt');
    return { s, go, openfluor, ivl, c3, VERDICT, SOURCES };
  },
  template: `
  <div class="col gap-8" data-mblfplus-compare>
    <Seg v-model="s.source" :options="SOURCES" small/>
    <template v-if="s.source === 'parafac'">
      <p class="fp-note" v-if="s.options && !s.options.parafac.length">The project has no PARAFAC model yet: fit one on the PARAFAC page first, or paste a table.</p>
      <label class="small" v-else-if="s.options">PARAFAC model <select v-model="s.pick" data-mblfplus-compare-pick>
        <option v-for="o in s.options.parafac" :key="o.id" :value="o.id">{{ o.title || o.id }} ({{ o.nfac }} components{{ o.stale.length ? ', outdated' : '' }})</option></select></label>
    </template>
    <template v-else>
      <textarea v-model="s.text" rows="5" placeholder="Paste an OpenFluor model file or the loadings CSV of the PARAFAC page" data-mblfplus-compare-text></textarea>
      <input v-model="s.name" placeholder="A name for this table (optional)" class="input sm"/>
    </template>
    <div class="row gap-8">
      <button type="button" class="btn sm primary" :disabled="s.busy || (s.source === 'parafac' ? !s.pick : !s.text.trim())" @click="go" data-mblfplus-compare-go>Compare</button>
      <button type="button" class="btn sm" v-if="kind === 'bfp'" @click="openfluor" data-mblfplus-openfluor>Download for OpenFluor (TXT)</button>
    </div>
    <p class="small warn" v-if="s.error">{{ s.error }}</p>
    <template v-if="s.out">
      <p class="small" data-mblfplus-compare-text-out>{{ s.out.text }}</p>
      <div class="table-wrap"><table class="table" data-mblfplus-compare-table>
        <thead><tr><th>Class</th><th>Component</th>
          <template v-if="s.out.kind === 'spectra'"><th>Emission</th><th>Excitation</th></template><th v-else>Surface</th><th>Verdict</th></tr></thead>
        <tbody><tr v-for="p in s.out.pairs" :key="p.k">
          <td>{{ p.class }}<span class="muted xs" v-if="p.empty"> (may be empty)</span></td><td>{{ p.component }}</td>
          <template v-if="s.out.kind === 'spectra'"><td>{{ ivl(p.emission) }}</td><td>{{ ivl(p.excitation) }}</td></template><td v-else>{{ ivl(p.surface) }}</td>
          <td :class="p.verdict === 'different' ? 'warn' : ''">{{ VERDICT[p.verdict] }}</td></tr></tbody>
      </table></div>
      <p class="fp-note">{{ s.out.grid.text }} Tucker congruence, posterior median with the 90 % interval over the draws; classes and components paired one to one. {{ s.out.reference.note }}</p>
    </template>
  </div>`,
};
