# The API of the add-on (`/api/addon/treatment`)

A read-out is a key: `peak:B|T|A|M|C|N|D`, `region:I..V`, `component:K` (needs `model`), `abs:WL`, `point:EX:EM`, `box:EX0-EX1:EM0-EM1` (a volume), `var:<key of a variable>`. At most 16 at a time. Only included samples take part.

| Route | Takes | Gives |
|---|---|---|
| `GET /choices` | | the built-in read-outs with `available`, the PARAFAC `models` (fitted or applied results), the titles of `saved` models not applied yet, the range of the `absorbance`, `dilution_corrected` |
| `GET /levels?key=` | a variable | its `levels` with their numbers of samples |
| `POST /removals/check` | the request below | `n_pairs`, `pairs`, `alone`, `averaged`; nothing is computed |
| `POST /removals` (job) | `step`, `before`, `after`, `pair`, `readouts`, `model`, `stands_for` (`{read-out: component number}`, by default the main one), `interval` (`t`, `bootstrap`), `min_share` (0.8), `title`, `replace` | `{rid}` of the result `treatment-removals-N` |
| `POST /doses/check` | the request below | the bottles of every series |
| `POST /doses` (job) | `dose`, `reference` (null or `{key, level}`), `series`, `dilutions`, `readouts`, `model`, `removal` (0 to 1), `at` (a dose or null), `error` (`relative`, `constant`), `floor` (`free`, `zero`), `isotherm`, `unit`, `title`, `replace` | `{rid}` of the result `treatment-doses-N` |
| `GET /removals/{rid}`, `GET /doses/{rid}` | | `{result, payload}` |
| `GET /removals/{rid}/export?what=` | `summary`, `pairs`, `contrasts`, `shares` | a CSV with its notes |
| `GET /doses/{rid}/export?what=` | `doses`, `bottles`, `curves`, `isotherms` | a CSV with its notes |

## Variables of a result

`removal_<read-out>` on the samples after the step; `remaining_<read-out>` on the bottles. Both are fractions and carry their caveats into the variable catalogue.

## Caveats

`fluoviz_addon_treatment/server/caveats.py` holds the texts. Identifiers that FluoViz does not know yet are shown as plain notes.
