// The basis of the EEM (review item 25): Gaussian process on the grid, or tensor product (emission x excitation), from GET /defaults `eem_bases`
// [{value, label, words, max_points}].  It sets `settings.eem_basis` (the request field `input.eem_basis`).  Self-contained: mount it with :settings and :defaults.
import { computed } from 'vue';
import { Seg } from '/static/js/components/Common.js';

export const FPCA_WORDS = 'A basis from a functional PCA of the samples is not offered: the classes are the exponential of a smooth surface built from the basis, and data-driven '
  + 'components are close to zero where the samples have little signal, so they would force every class to a floor there; they would also take whole shapes from the data, where the Gaussian-process basis takes from them only a kernel and its length-scales (below).';

export const PlusBasisChoice = {
  name: 'PlusBasisChoice',
  components: { Seg },
  props: { settings: { type: Object, required: true }, defaults: { type: Object, default: null } },
  setup(props) {
    const bases = computed(() => (props.defaults && props.defaults.eem_bases) || [{ value: 'gp', label: 'Gaussian process on the grid', words: '', max_points: 2500 }]);
    const cur = computed(() => bases.value.find((b) => b.value === (props.settings.eem_basis || 'gp')) || bases.value[0]);
    const options = computed(() => bases.value.map((b) => ({ value: b.value, label: b.label })));
    const value = computed({ get: () => props.settings.eem_basis || 'gp', set: (v) => { props.settings.eem_basis = v; } });
    return { options, cur, value, FPCA_WORDS };
  },
  template: `
  <div class="col gap-8" data-mblfplus-eem-basis>
    <Seg v-model="value" :options="options" small/>
    <p class="fp-note" v-if="cur">{{ cur.words }}</p>
    <p class="fp-note muted">{{ FPCA_WORDS }}</p>
  </div>`,
};
