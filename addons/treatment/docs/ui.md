# Treatment add-on: the interface (contract for the Help guide and for the tests)

*Words in bold are labels the pages show exactly. The Help guide quotes them with `<Ui>`. A test looks for every bold label in the files of `web/` and for every `<Ui>` word of the guide in this file.*

## Where things are

* Sidebar: group **Experimental methods**, items **Removals** and **Dose series**, each with the badge **add-on**. Routes `/removals` and `/doses`.
* Help: the guide tab **Treatment** (`#/help?tab=addon:treatment:treatment`). The button **How to read this** in the head of each page opens its page of the guide.
* Both pages have the same order: result bar, two cards with the choices, the button, the result, **What these numbers cannot say**, **Downloads**.

## The choice of the read-outs (both pages)

* **PARAFAC model** (**No model**, or a fitted or applied model), **Peaks**, **Regions**, **Components**, **Absorbance at (nm)**, **Point or box (nm)**, **Another variable**, and the row **Added** with what was added by hand.

## Page Removals: **Removals (add-on)**

* Card **The samples**: **Variable of the step**, **Before the step**, **After the step**, **Pair the samples by**, and a sentence with the number of pairs.
* Card **The read-outs**: the choice of the read-outs, **Component each peak or region stands for** (**Its main component**), **Interval of the mean** (**Student’s t** / **Bootstrap over pairs**), **Compute the removals**.
* **Removal of every read-out** (chart), **Summary** (table: **Main component**, **Its removal**, **Expected from the components**, the word **mixed**), **What each peak or region is made of** (chart), **Differences between read-outs** (table: **Damping**, **Components**, **Their difference**, the words **opposite sign**).
* Downloads: **Summary (CSV)**, **Every pair (CSV)**, **Differences (CSV)**, **Shares (CSV)**.

## Page Dose series: **Dose series (add-on)**

* Card **The bottles**: **Variable of the dose**, **Unit**, **Bottles without carbon** (**Those with a dose of 0**), **Value of the bottles without carbon**, **One series per**, **The series are dilutions of one water: compare them**.
* Card **The read-outs and the fit**: the choice of the read-outs, **Removal to reach**, **Removal at the dose**, **Errors** (**In proportion** / **Of one size**), **Part that stays at any dose** (**Estimated** / **None**), **Add the apparent isotherm (Freundlich)**, **Compute the dose series**.
* **Signal that remains against the dose** (chart, with the switch **Logarithmic dose**), **Dose for a removal of** (table: **Stays at any dose**, **Scatter**).
* **Apparent isotherm of** (chart) and **Apparent parameters of** (table with the rows **Against the dose**, **With a part that does not adsorb**, **Usual log-log line**), **One water at several dilutions** (table).
* Downloads: **Doses and fits (CSV)**, **Bottles (CSV)**, **Curves (CSV)**, **Apparent isotherms (CSV)**.
