// The pages of the guide "Treatment" (Help), in reading order.  The guide itself is ../help.js.
import { parts } from './parts.js';

const page = (id, icon, title, summary, template) => ({ id, icon, title, summary, component: { components: parts, template: `<div>${template}</div>` } });

export const startPage = page('start', 'lightbulb-alt', 'What the two pages are for', 'A step with samples before and after it; bottles with rising doses of carbon',
`<p class="lead">This add-on has two pages for studies of water treatment. <PLink path="/removals"><Ui>Removals (add-on)</Ui></PLink> compares samples taken before and after a step. <PLink path="/doses"><Ui>Dose series (add-on)</Ui></PLink> reads bottles of one water with rising doses of activated carbon.</p>
<p>Both pages use the same <b>read-outs</b>: the peaks of Coble (1996), the regions of Chen and colleagues (2003), the Fmax of the components of a PARAFAC model, the absorbance at any wavelength, points and boxes of your own, and any number your project has for its samples, such as the dissolved organic carbon.</p>
<Callout kind="warning"><b>Optional and experimental.</b> A read-out of fluorescence is a signal, not a concentration. It says how much of that signal a treatment takes away. It does not say how much organic matter or how much of a pollutant is removed.</Callout>
<h2>Before you start</h2>
<ul>
<li>Correct the EEMs in the same way for every sample, the inner-filter effect included. A strong water loses signal to this effect before treatment and not after, and its removal then looks too small.</li>
<li>Give the samples the variables that the pages ask for: the point or stage, the date or campaign, the dose. You can type or import them on the page <PLink path="/metadata"><Ui>Metadata & features</Ui></PLink>.</li>
<li>If you want to know what a peak is made of, fit a PARAFAC model first, or apply a saved one to these samples on the page <PLink path="/models"><Ui>Saved models</Ui></PLink>.</li>
</ul>`);

export const removalsPage = page('removals', 'filter', 'Removals across a step', 'Pairs, the mean and its interval, the differences between read-outs',
`<p class="lead">The removal of a signal is <b>1 − after / before</b>, for each pair of samples. 0 % means that nothing changed, and a negative removal means that the signal rose.</p>
<h2>The samples</h2>
<p>Choose the <Ui>Variable of the step</Ui>, its values <Ui>Before the step</Ui> and <Ui>After the step</Ui>, and the variable to <Ui>Pair the samples by</Ui>. Samples with the same value in the pairing variable belong together. If a pair has more than one sample on a side, the signals of that side are averaged. Samples without a partner are left out, and the page names them. Excluded samples and blanks never take part.</p>
<h2>The chart and the summary</h2>
<p><Ui>Removal of every read-out</Ui> draws each pair as a dot and the mean over the pairs as a diamond with its 95 % interval. The interval comes from Student’s t, or from drawing the pairs again (<Ui>Bootstrap over pairs</Ui>). It describes how much the removal differs between the pairs. It treats them as independent. Ten samples of one plant in one week are not ten independent pairs, and the interval is then too narrow.</p>
<p>The CSV also has the typical removal from the mean of the logarithms of after / before, which one odd pair moves less.</p>
<h2>Differences between read-outs</h2>
<p>Is the tryptophan-like peak removed more than the humic-like one? <Ui>Differences between read-outs</Ui> answers with the mean difference over the pairs. The p-value is adjusted for the number of differences in the table (Holm’s method). Read the next page before you explain such a difference: <GLink to="selectivity">what a peak is made of</GLink>.</p>`);

export const selectivityPage = page('selectivity', 'layer-group', 'What a peak is made of', 'Shares, the weighted mean, damped and reversed differences',
`<p class="lead">A peak or a region reads everything that fluoresces there. Its removal is therefore a <b>weighted mean</b> of the removals of all the fluorophores in it. The weights are their shares of the signal <b>before</b> the step.</p>
<h2>The shares</h2>
<p>With a PARAFAC model the page computes how much of the signal of each peak or region every component gives, sample by sample. <Ui>What each peak or region is made of</Ui> draws the median over the pairs. In the summary, <Ui>Main component</Ui> names the largest one. The word <Ui>mixed</Ui> means that no component gives 80 % of the signal. <Ui>Expected from the components</Ui> adds the removals of the components with these weights. It should be close to the removal that was measured. If it is not, the model describes the signal of that place badly.</p>
<Callout kind="warning">These are shares of the <b>fluorescence signal</b> in one place. Fluorophores differ in how strongly they fluoresce (Wünsch, Murphy and Stedmon 2015), so a share says nothing about the composition of the organic matter. The shares also belong to one model: another number of components gives other shares.</Callout>
<h2>Damped and reversed differences</h2>
<p>Take two peaks, one named after component a and the other after component b. If the first holds 80 % of a and the second still holds 35 % of it, the difference between the two peaks is only 0.80 − 0.35 = 0.45 times the difference between the two components. The table calls this factor <Ui>Damping</Ui>. To see such a difference as clearly as with the components, you would need about 1 / 0.45² ≈ 5 times as many pairs.</p>
<p>By default each peak stands for its main component. If you read a peak as another one, say so under <Ui>Component each peak or region stands for</Ui>. A peak at the place of tyrosine, for example, often holds more of the tryptophan-like component. The factor can then be below zero: the peak named after a holds less of a than the other peak does, and the two peaks point the wrong way. With more than two components a third one can also turn the difference round. The page marks both cases with <Ui>opposite sign</Ui>.</p>
<h2>When the components mislead too</h2>
<p>PARAFAC gives every component one spectrum (Murphy and colleagues 2013). If the step shifts a spectrum, for example through a change of pH, the removal of the component is biased. Look at the residuals of the samples after the step before you trust the removals of the components.</p>`);

export const dosesPage = page('doses', 'chart-line', 'Dose series', 'The curve, its band, the dose for a stated removal',
`<p class="lead">A dose series is a set of bottles with the same water and rising doses of carbon. The page draws how much of each signal remains and reads from the curve the dose that removes the part you state.</p>
<h2>The bottles</h2>
<p>Choose the <Ui>Variable of the dose</Ui>. The <Ui>Bottles without carbon</Ui> are those with a dose of 0, or those that another variable marks. Prepare three or more of them and treat them like the others, contact time and filter included, because every fraction is divided by their signal. With <Ui>One series per</Ui> you get one curve for each water, carbon or contact time.</p>
<h2>The curve</h2>
<p>The fitted curve is S(D) = S₀ · [f + (1 − f) / (1 + (D / D50)^h)]. S₀ is the signal without carbon. It is fitted together with the rest, so its error is part of the intervals. D50 and h give the position and the steepness of the curve, and f is the <Ui>Part that stays at any dose</Ui>. The curve is a description and has no theory of adsorption in it. The dose stays on the horizontal axis because it is known best.</p>
<p>Errors <Ui>In proportion</Ui> to the signal are the usual choice. Take <Ui>Of one size</Ui> when little signal is left and it is close to the noise of the instrument; bottles with a signal of zero or below can then stay in the fit.</p>
<h2>The dose for a removal</h2>
<p>The table <b>Dose for a removal</b> gives the dose with a 95 % interval. The interval holds every dose for which some curve still agrees with the bottles (a profile interval), so it can be longer on one side. <i>More than 40</i> means that the bottles set no upper limit. <i>Beyond the doses tried</i> means that the curve was read past the last bottle: add a higher dose. This number is the best one to compare waters and carbons with.</p>
<Callout kind="warning">The curve belongs to the fluorescence or the absorbance. A pollutant can follow another curve in the same water. Studies that predict pollutants from such signals calibrate the relation for each water and carbon (Zietzschmann and colleagues 2014; Altmann and colleagues 2016).</Callout>`);

export const isothermPage = page('isotherm', 'analysis', 'The apparent isotherm', 'Why it is apparent; the exponent of a mixture; both axes; dilution',
`<p class="lead">Switch on <Ui>Add the apparent isotherm (Freundlich)</Ui> to see the uptake per dose, (S₀ − S) / D, against the signal left, S. The page always calls it <b>apparent</b>, because the signal follows a mixture and not one substance.</p>
<h2>Two lines</h2>
<p>The full line (<Ui>Against the dose</Ui>) is the Freundlich equation put into the mass balance of the bottle, S₀ − S = D · K · S^(1/n), and fitted to S against the dose. The dashed line (<Ui>Usual log-log line</Ui>) is the straight line through the logarithms. In the usual plot S stands on both axes: an error that makes S too large makes the uptake too small, and the point moves along a slanted line (Kinniburgh 1986; El-Khaiary and Malash 2011; Tran and colleagues 2017). This hardly matters where most of the signal is removed. Where little is removed it tilts the line a lot. The sentence under the table says how far, for your doses and your scatter.</p>
<h2>What the exponent does not say</h2>
<ul>
<li><b>An exponent 1/n above 1 is not a sign of unfavourable adsorption here.</b> In a mixture the parts that adsorb best go first, and what is left adsorbs worse. The exponent of the whole then exceeds 1 even if every part adsorbs linearly.</li>
<li><b>A part that does not adsorb spoils the exponent.</b> Near that part the uptake falls to zero while signal is left, and the exponent grows without limit. The row <Ui>With a part that does not adsorb</Ui> fits this part as well (compare Schmit and Wells 2002).</li>
<li><b>A usual line that slopes downwards</b> is not an isotherm of one substance. It comes from competition or from an error in S₀.</li>
<li><b>Few or similar removals do not fix the exponent.</b> Plan doses that remove between 20 and 90 %. If the interval of 1/n is wide, do not report the exponent.</li>
</ul>
<h2>What K does not say</h2>
<p>The unit of K contains the unit of the read-out, to the power 1 − 1/n. It changes with the instrument, with the correction and from peak to peak. Compare the fraction that remains at the same dose instead, or the loading at S₀, which the table gives as a fraction of S₀ for each unit of dose.</p>
<h2>Dilution</h2>
<p>The parameters depend on the concentration at the start. This is well known for pollutants that compete with organic matter (Najm, Snoeyink and Richard 1991; Knappe and colleagues 1998), and it holds for the organic matter itself. If you have the same water at several dilutions, choose the dilution under <Ui>One series per</Ui> and switch on <Ui>The series are dilutions of one water: compare them</Ui>. The page then tests two descriptions. In the first, one isotherm fits every dilution, as for a single substance. In the second, the same part remains at the same dose whatever the dilution. For this comparison the signals must be those in the bottles, so the dilution correction must be off.</p>`);

export const limitsPage = page('limits', 'book-open', 'Limits and references', 'What is not here; the literature',
`<p class="lead">Every result ends with the card <Ui>What these numbers cannot say</Ui>. The same sentences go into the notes file beside every CSV and into the pictures.</p>
<h2>What the pages do not do</h2>
<ul>
<li>They do not know the error of a single measurement. If you have replicate measurements, give them the same pair and they are averaged.</li>
<li>The intervals do not allow for pairs that belong to the same plant or campaign.</li>
<li>The shares have no interval of their own: the uncertainty of the PARAFAC model is not carried into them.</li>
<li>They do not predict pollutants, columns or breakthrough, and they do not model competition between substances.</li>
</ul>
<h2>References</h2>
<ul class="refs">
<li>Altmann, J., Massa, L., Sperlich, A., Gnirss, R., Jekel, M. (2016). UV254 absorbance as real-time monitoring and control parameter for micropollutant removal in advanced wastewater treatment with powdered activated carbon. <i>Water Research</i> 94.</li>
<li>Chen, W., Westerhoff, P., Leenheer, J. A., Booksh, K. (2003). Fluorescence excitation–emission matrix regional integration to quantify spectra for dissolved organic matter. <i>Environmental Science & Technology</i> 37.</li>
<li>Coble, P. G. (1996). Characterization of marine and terrestrial DOM in seawater using excitation–emission matrix spectroscopy. <i>Marine Chemistry</i> 51.</li>
<li>El-Khaiary, M. I., Malash, G. F. (2011). Common data analysis errors in batch adsorption studies. <i>Hydrometallurgy</i> 105, 314–320.</li>
<li>Kinniburgh, D. G. (1986). General purpose adsorption isotherms. <i>Environmental Science & Technology</i> 20, 895–904.</li>
<li>Knappe, D. R. U., and colleagues (1998). Predicting the capacity of powdered activated carbon for trace organic compounds in natural waters. <i>Environmental Science & Technology</i> 32, 1694–1698.</li>
<li>Murphy, K. R., Stedmon, C. A., Graeber, D., Bro, R. (2013). Fluorescence spectroscopy and multi-way techniques. PARAFAC. <i>Analytical Methods</i> 5.</li>
<li>Najm, I. N., Snoeyink, V. L., Richard, Y. (1991). Effect of initial concentration of a SOC in natural water on its adsorption by activated carbon. <i>Journal AWWA</i> 83(8), 57–63.</li>
<li>Schmit, K. H., Wells, M. J. M. (2002). Preferential adsorption of fluorescing fulvic and humic acid components on activated carbon using flow field-flow fractionation analysis. <i>Journal of Environmental Monitoring</i> 4(1).</li>
<li>Tran, H. N., You, S.-J., Hosseini-Bandegharaei, A., Chao, H.-P. (2017). Mistakes and inconsistencies regarding adsorption of contaminants from aqueous solutions: a critical review. <i>Water Research</i> 120, 88–116.</li>
<li>Wünsch, U. J., Murphy, K. R., Stedmon, C. A. (2015). Fluorescence quantum yields of natural organic matter and organic compounds: implications for the fluorescence-based interpretation of organic matter composition. <i>Frontiers in Marine Science</i> 2.</li>
<li>Zietzschmann, F., and colleagues (2014). Estimating organic micro-pollutant removal potential of activated carbons using UV absorption and carbon characteristics. <i>Water Research</i> 56.</li>
</ul>`);

export const PAGES = [startPage, removalsPage, selectivityPage, dosesPage, isothermPage, limitsPage];
export const IDS = PAGES.map((p) => p.id);
