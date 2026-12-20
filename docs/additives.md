# Food Additives: Research Table & Maintenance Guide

**Data File:** `data/additive_warnings.json`  
**Detector & Validator:** `src/additive_detector.py`  
**Test Suite:** `tests/test_additive_warnings.py`  
**Last Reviewed:** 2026-10-27  
**Review Frequency:** At least once every 12 months  
**Evidence Framework:** *Journal of Food Allergy* (2021), *Allergo Journal International* (2022), Skypala et al. (2015), Andreozzi et al. (2019), and official EU/Codex/FDA registers.

---

## 1. Principles & Evidence Standard

Additive hypersensitivity is clinically rare (estimated at ~0.01%–0.23% in the general population; 2%–7% in atopic cohorts). AllerScan presents additive notes under strict guidelines:

1. **Small, calm, and honest**:
   - Never use red alerts, warning banners, emergency icons, or alarmist styling.
   - Never affect the primary allergy verdict, risk score, severity triage, or ML confidence cards.
   - Clearly state that reactions to additives are rare.
2. **Evidence-based only**:
   - Every additive must cite peer-reviewed clinical immunology or allergy literature.
   - Blog posts, lifestyle detox claims, unverified petitions, and "toxic chemical" lists are strictly banned.
3. **Medical disclaimer**:
   - Every detailed card must display:
     *"If you think you react to this, ask an allergist; reactions to additives are hard to prove and are rarely confirmed in tests."*

## 2. Evidence Tiers

| Tier | Category | Default Display | Clinical Criteria |
|---|---|---|---|
| **Tier 1** | Regulated / Well Documented | **Visible** | Legally mandated warning/declaration (e.g. sulfites > 10 ppm) or established IgE-mediated anaphylaxis with high sensitization rates (e.g. carmine/cochineal extract). |
| **Tier 2** | Case Reports of Allergic Reactions | **Visible** | Published, peer-reviewed clinical case reports of IgE-mediated anaphylaxis, urticaria, or angioedema with positive skin prick / challenge tests (e.g. annatto, carrageenan, guar gum, erythritol). |
| **Tier 3** | Commonly Blamed (Unconfirmed) | **Hidden by Default** | Substances widely suspected or blamed by consumers (e.g. MSG, aspartame, BHA/BHT, nitrites, benzoates, azo dyes), but double-blind placebo-controlled food challenges (DBPCFC) have failed to demonstrate reproducible causal reactions. Only displayed if the user toggles *"Also show additives with weak evidence"*. |

---

## 3. Additive Research Table

The machine-readable source of truth is `data/additive_warnings.json`; the table below provides the clinical rationale, evidence tier, and citations.

| ID | Display Name | E / INS Numbers | Class & Origin | Tier | Relevant Groups | Reported Reactions | Rarity Statement | Citable Sources | Plain Summary |
|---|---|---|---|---|---|---|---|---|---|
| `sulfites` | **Sulfites / Sulphur Dioxide** | E220, E221, E222, E223, E224, E225, E226, E227, E228 | preservative (chemical) | **Tier 1** | people with asthma (especially steroid-dependent asthma) | bronchospasm, wheezing, coughing, asthma exacerbation, flushing | Affects an estimated 3% to 10% of individuals with asthma; under 0.1% in the general non-asthmatic population. | [Skypala et al. Clin Transl Allergy 2015; 5:34](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636)<br>[Journal of Food Allergy 2021; Adverse reactions to food additives](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Sulfites are widespread preservatives that can trigger sudden wheezing or tightness in the chest, primarily in people who have asthma. |
| `carmine` | **Carmine / Cochineal Extract** | E120 | colour (natural) | **Tier 1** | individuals with house dust mite or crustacean (shrimp) allergy, patients with unexplained food anaphylaxis | anaphylaxis, urticaria, angioedema, bronchospasm | Documented cause of true IgE-mediated food allergy; about 3% of patients with suspected additive symptoms were sensitized in clinical studies. | [Allergo Journal International 2022; Anaphylaxis to food additives](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021; Adverse reactions to food additives](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Carmine is a natural crimson red colour extracted from insects that can cause genuine allergic reactions including hives, facial swelling, or anaphylaxis. |
| `sulfite_caramel` | **Sulfite Caramel Colours (Class II & IV)** | E150b, E150d | colour (semi-synthetic) | **Tier 1** | people with asthma or sulfite sensitivity | bronchospasm, wheezing, asthma flare | Contains residual bound and free sulfites that can trigger symptoms in sensitive asthmatics. | [Skypala et al. Clin Transl Allergy 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Sulfite caramel colours are brown colorings manufactured with sulfites, which can release residual sulfites and trigger wheezing in asthmatics. |
| `annatto` | **Annatto / Bixin / Norbixin** | E160b, E160b(i), E160b(ii) | colour (natural) | **Tier 2** | children and adults with idiopathic hives or swelling | urticaria, angioedema, anaphylaxis (rare) | Rare cause of IgE reactions, but one of the natural colours most frequently confirmed in anaphylaxis workups. | [Journal of Food Allergy 2021; Adverse reactions to food additives](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022; Anaphylaxis to food additives](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Annatto is a yellow-orange plant extract used in cheeses and snacks that has been confirmed in rare cases to trigger hives or anaphylaxis. |
| `guar_gum` | **Guar Gum** | E412 | thickener (natural) | **Tier 2** | individuals with legume allergy (soy, peanut), occupational flour handlers | urticaria, angioedema, bronchospasm, anaphylaxis (rare) | A few isolated clinical case reports of contact hives, asthma, and rare anaphylaxis. | [Allergo Journal International 2022; 10.1007/s40629-022-00203-y](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021; PMC11250194](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Guar gum is a natural thickening agent made from legume seeds that has caused rare confirmed cases of anaphylaxis, especially in people with legume allergies. |
| `gum_arabic` | **Gum Arabic / Acacia Gum** | E414 | thickener (natural) | **Tier 2** | confectionery workers, sensitized atopic patients | asthma, rhinitis, urticaria, anaphylaxis (rare) | Well-known occupational inhalant allergen; dietary systemic reactions are exceptionally rare. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Gum arabic is a tree sap stabilizer that is a recognized occupational allergen and has caused isolated case reports of food-triggered allergic reactions. |
| `locust_bean_gum` | **Locust Bean Gum (Carob Gum)** | E410 | thickener (natural) | **Tier 2** | infants on anti-reflux formula, legume-allergic individuals | urticaria, infant digestive regurgitation, bronchospasm, anaphylaxis (rare) | Scattered medical case reports in infants and legume-sensitized patients. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Locust bean gum is a thickening agent milled from carob seeds that can rarely cause allergic reactions or infant feeding intolerance. |
| `carrageenan` | **Carrageenan** | E407, E407a | thickener (natural) | **Tier 2** | patients with red meat / alpha-gal allergy, patients with unexplained food anaphylaxis | anaphylaxis, angioedema, gastrointestinal cramps | A small series of documented life-threatening anaphylaxis cases confirmed via skin and IgE tests. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Carrageenan is a seaweed extract used to thicken puddings and dairy that has been documented in rare case reports to cause severe anaphylaxis. |
| `carboxymethylcellulose` | **Carboxymethylcellulose (Cellulose Gum)** | E466 | thickener (semi-synthetic) | **Tier 2** | patients undergoing barium meal contrast, consumers of diet drinks and thickeners | anaphylaxis, urticaria, angioedema, hypotension | Repeatedly identified as a hidden cause in severe unexplained anaphylaxis workups. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Carboxymethylcellulose is a modified cellulose thickener that is an established, though rare, hidden trigger of severe allergic anaphylaxis. |
| `pectin` | **Pectin** | E440, E440i, E440ii | thickener (natural) | **Tier 2** | individuals allergic to cashew nut or pistachio, pectin manufacturing workers | anaphylaxis, urticaria, facial swelling, asthma | Isolated clinical reports of severe IgE anaphylaxis; cross-reacts with cashew and pistachio. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Pectin is a natural fruit gelling agent that can rarely provoke anaphylaxis, particularly in people with cashew or pistachio allergies. |
| `tragacanth` | **Tragacanth Gum** | E413 | thickener (natural) | **Tier 2** | legume-allergic patients, bakers and confectioners | anaphylaxis, asthma, urticaria | Well-known occupational allergen with scattered case reports of severe dietary anaphylaxis. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Gum tragacanth is a legume-derived plant resin that has been linked to rare but severe allergic reactions and anaphylaxis. |
| `erythritol` | **Erythritol** | E968 | sweetener (semi-synthetic) | **Tier 2** | consumers of keto, sugar-free, or zero-calorie foods | anaphylaxis, urticaria, angioedema, wheezing | Multiple published clinical case reports confirm immediate IgE-mediated urticaria and anaphylaxis. | [Journal of Food Allergy 2021; PMC11250194](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022; 10.1007/s40629-022-00203-y](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Erythritol is a zero-calorie sugar alcohol that has been documented in multiple clinical reports to cause immediate allergic hives and anaphylaxis. |
| `mannitol` | **Mannitol** | E421, E421i, E421ii | sweetener (semi-synthetic) | **Tier 2** | patients reacting to chewable tablets, mints, or diet foods | anaphylaxis, urticaria, angioedema, hypotension | Extremely rare; confirmed in isolated case reports as an IgE-mediated trigger. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Mannitol is a sugar alcohol sweetener with rare but confirmed clinical case reports of life-threatening allergic reactions. |
| `psyllium` | **Psyllium Husk (Ispaghula)** | None | thickener (natural) | **Tier 2** | healthcare workers/caregivers who handle laxative powders, consumers of high-fiber cereals | anaphylaxis, bronchospasm, urticaria, throat tightness | Established cause of severe anaphylaxis after prior inhalation or occupational sensitisation. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Psyllium husk is a natural plant fiber that can cause severe anaphylaxis, especially in people previously sensitised through handling fiber powders. |
| `polysorbate_80` | **Polysorbate 80** | E433 | thickener (semi-synthetic) | **Tier 2** | individuals with excipient allergy, patients reacting to commercial dressings/ice creams | anaphylaxis, urticaria, hypotension, bronchospasm | Recognized cause of excipient-induced anaphylaxis; food-borne reactions are rare but verified. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Polysorbate 80 is an emulsifier that has been verified in medical case reports to cause rare but severe allergic anaphylaxis. |
| `paprika_extract` | **Paprika Extract (Capsanthin / Capsorubin)** | E160c | colour (natural) | **Tier 2** | individuals allergic to bell peppers, chili, or nightshades, celery-mugwort-spice syndrome | urticaria, angioedema, asthma, anaphylaxis (rare) | Infrequent cause of food allergy; reactions occur mostly in individuals cross-sensitised to Capsicum. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Paprika extract is a natural red-orange colouring from sweet peppers that can provoke allergic reactions in individuals allergic to peppers. |
| `saffron_extract` | **Saffron Extract** | None | colour (natural) | **Tier 2** | saffron harvesters, individuals cross-reactive to olive or mugwort pollen | anaphylaxis, urticaria, rhinoconjunctivitis | Rare cause of severe food allergy; verified by skin prick and basophil activation tests. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Saffron is an expensive natural spice and colour that has been documented in rare case reports to cause IgE-mediated anaphylaxis. |
| `shellac` | **Shellac (Confectioner's Glaze)** | E904 | glazing agent (natural) | **Tier 2** | individuals with contact allergy to insect resins, frequent candy consumers | contact cheilitis, stomatitis, urticaria, facial swelling | Recognized cause of contact cheilitis; severe immediate systemic food reactions are exceedingly rare. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Shellac is an insect-derived glossy glaze on candies and pills that can occasionally trigger lip swelling, mouth irritation, or hives. |
| `indigo_carmine` | **Indigo Carmine / Indigotine (Blue 2)** | E132 | colour (synthetic) | **Tier 2** | individuals with unexplained dye-induced anaphylaxis | anaphylaxis, severe hypotension, bronchospasm, urticaria | Documented in medical case reports as a cause of severe anaphylactoid reactions; dietary reactions are exceedingly rare. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Indigo Carmine is a deep blue synthetic dye known in medical literature to cause rare, severe allergic-like reactions with low blood pressure. |
| `patent_blue` | **Patent Blue V** | E131 | colour (synthetic) | **Tier 2** | patients undergoing surgical lymphatic procedures, atopic individuals | anaphylaxis, bronchospasm, urticaria | Well-known cause of anaphylaxis in clinical lymph node procedures; oral food cases are exceptionally rare. | [Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Patent Blue V is a synthetic blue colour that has documented case reports of severe allergic reactions and anaphylaxis. |
| `tartrazine` | **Tartrazine (Yellow 5)** | E102 | colour (synthetic) | **Tier 3** | individuals with chronic urticaria or aspirin-sensitive asthma reporting sensitivities | urticaria, eczema flare, asthma (unconfirmed) | Double-blind placebo-controlled trials have consistently found reactions in fewer than 1% of suspected patients; widely perceived sensitivities are rarely test-confirmed. | [Journal of Food Allergy 2021; Adverse reactions to food additives](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Andreozzi et al. Acta Biomed 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6502174) | Tartrazine is a bright yellow synthetic dye that was historically blamed for asthma and hives, though rigorous blinded medical trials have not confirmed this link. |
| `sunset_yellow` | **Sunset Yellow FCF (Yellow 6)** | E110 | colour (synthetic) | **Tier 3** | individuals with chronic spontaneous urticaria | urticaria, non-specific intolerance (unconfirmed) | Controlled challenge studies have rarely confirmed reactions; immunologic mechanisms have not been established. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Andreozzi et al. Acta Biomed 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6502174) | Sunset Yellow is an orange-yellow synthetic food dye occasionally suspected of causing hives, but controlled allergy testing has not confirmed a link. |
| `allura_red` | **Allura Red AC (Red 40)** | E129 | colour (synthetic) | **Tier 3** | people reporting sensitivities to synthetic dyes | urticaria, eczema flare (unconfirmed) | Extremely rare anecdotal reports; blinded trials show no reproducible allergic reactions above placebo. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Allura Red is a common red synthetic dye that has been blamed for hives in personal reports, but placebo-controlled studies have not demonstrated allergic reactions. |
| `brilliant_blue` | **Brilliant Blue FCF (Blue 1)** | E133 | colour (synthetic) | **Tier 3** | consumers concerned with synthetic dyes | urticaria (unconfirmed) | Documented allergic reactions are virtually non-existent in clinical literature. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Brilliant Blue is a synthetic food colouring with an exceptionally safe record, where reported skin reactions remain unconfirmed in clinical testing. |
| `benzoates` | **Benzoates (Sodium Benzoate)** | E210, E211, E212, E213 | preservative (synthetic) | **Tier 3** | patients with chronic spontaneous urticaria or nasal polyps | urticaria, angioedema, rhinitis, asthma flare (poorly reproducible) | True adverse reactions are proven in under 1-2% of tested individuals with chronic urticaria, and are virtually absent in the general population. | [Skypala et al. Clin Transl Allergy 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Sodium benzoate is a common preservative widely blamed for hives and asthma, but blinded hospital challenges rarely confirm a true reaction. |
| `sorbates` | **Sorbates (Potassium Sorbate)** | E200, E202, E203 | preservative (synthetic) | **Tier 3** | individuals with contact skin sensitivity | contact hives, oral irritation (systemic reactions unconfirmed) | Oral systemic allergic reactions are extremely rare and lack confirmation in controlled challenges. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Skypala et al. Clin Transl Allergy 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636) | Potassium sorbate is an antifungal preservative that can irritate the skin directly, but rarely or never causes internal allergic reactions. |
| `msg` | **Monosodium Glutamate (MSG)** | E621 | flavour enhancer (semi-synthetic) | **Tier 3** | individuals reporting self-perceived MSG sensitivity | temporary headache, flushing, numbness, sweating (historical complaints; not reproducible under blinded challenge) | Placebo-controlled double-blind trials consistently show that adverse reactions to MSG do not exceed placebo rates. | [Skypala et al. Clin Transl Allergy 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636)<br>[Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194) | Monosodium glutamate is a savory flavour enhancer widely accused of causing headaches and flushing, but controlled blinded trials have found no reproducible allergy. |
| `aspartame` | **Aspartame** | E951 | sweetener (synthetic) | **Tier 3** | individuals reporting artificial sweetener sensitivity | headache, urticaria, mood changes (unconfirmed in DBPCFC) | Multiple rigorous double-blind challenges have failed to verify any immunologic or reproducible intolerance. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Andreozzi et al. Acta Biomed 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6502174) | Aspartame is an artificial sweetener commonly suspected of triggering headaches and hives, though blinded clinical trials show no more reactions than a dummy pill. |
| `bha_bht` | **BHA & BHT (Butylated Hydroxyanisole / Hydroxytoluene)** | E320, E321 | antioxidant (synthetic) | **Tier 3** | patients with chronic spontaneous urticaria | chronic hives, dermatitis (historical reports; unconfirmed in blinded challenges) | Extremely weak evidence base; almost never confirmed in blinded oral challenges. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Skypala et al. Clin Transl Allergy 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636) | BHA and BHT are synthetic antioxidants that preserve fats, with historical claims of worsening hives that modern allergy testing has failed to verify. |
| `nitrites` | **Nitrates & Nitrites (Sodium Nitrite)** | E249, E250, E251, E252 | preservative (synthetic) | **Tier 3** | individuals sensitive to vasodilating chemicals, headache sufferers | headache, facial flushing, dizziness (non-allergic vascular response) | Aside from rare vascular flushing or isolated case reports, convincing evidence for an allergic reaction is absent. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Skypala et al. Clin Transl Allergy 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636) | Nitrites and nitrates are meat-curing salts that can cause mild facial flushing or headaches from blood vessel dilation, but do not cause true food allergies. |
| `gallates_tbhq` | **Propyl Gallate & TBHQ** | E310, E319 | antioxidant (synthetic) | **Tier 3** | individuals with contact allergy to cosmetics or lip balms | contact cheilitis, oral burning, urticaria (unconfirmed) | Oral systemic reactions have not been demonstrated in clinical trials. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Skypala et al. Clin Transl Allergy 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604636) | Propyl gallate and TBHQ are oil antioxidants that can cause contact skin rash, but have not been proven to cause internal food allergies. |
| `curcumin` | **Curcumin (Turmeric Extract)** | E100, E100i, E100ii | colour (natural) | **Tier 3** | individuals with contact allergy to spices | contact dermatitis, skin redness (oral ingestion reactions unconfirmed) | Contact allergy is known, but ingestion-related allergic reactions are practically unknown in clinical challenge studies. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Andreozzi et al. Acta Biomed 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6502174) | Curcumin is the yellow pigment from turmeric that can irritate the skin upon direct contact, but rarely causes allergic problems when eaten. |
| `caramel_plain` | **Plain Caramel Colours (Class I & III)** | E150a, E150c | colour (semi-synthetic) | **Tier 3** | consumers concerned about food colourings | non-allergic complaints (unconfirmed) | Allergic reactions are practically non-existent in clinical literature. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Allergo Journal International 2022](https://link.springer.com/article/10.1007/s40629-022-00203-y) | Plain and ammonia caramel colourings are heated sugar products that do not contain sulfites and have an established record of allergy safety. |
| `parabens` | **Parabens (Methyl / Ethyl / Propylparaben)** | E214, E215, E218, E219 | preservative (synthetic) | **Tier 3** | individuals with allergic contact dermatitis from cosmetics | contact eczema, skin redness (oral challenge unconfirmed) | Contact dermatitis is common, but oral dietary allergy is rarely proven in controlled medical tests. | [Journal of Food Allergy 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250194)<br>[Andreozzi et al. Acta Biomed 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6502174) | Parabens are antimicrobial preservatives that can cause topical skin rashes, but do not reliably produce food allergy reactions when swallowed. |

---

## 4. Extending the Database

### Step A: Verify Against Official Registers
Before adding an entry to `data/additive_warnings.json`, verify every identifier against at least one official register:
1. **EU Register of Authorized Food Additives** (DG SANTE)
2. **Codex Alimentarius International Numbering System (INS)** (FAO/WHO CXG 36-1989)
3. **US FDA Food Additive Status & Color Certification Lists** (21 CFR Parts 70–82, 170–189)

### Step B: Check Exclusions & Hard Boundaries
- **Foods & Primary Allergens**: Lupin, yeast, soy lecithin, wheat gluten, and milk casein belong in the core allergen knowledge base (`allergen_kb.py`), NOT in the additive file.
- **Gelatin**: Linked to beef/pork in the allergen KB; do not add as a synthetic chemical.
- **Vitamins**: Nutrient fortifiers (e.g. Vitamin E / tocopherol, Vitamin C / ascorbic acid) are not hypersensitivity additives.

### Step C: Add the Entry to `data/additive_warnings.json`
Append an object to the `"additives"` list adhering to this exact schema:

```json
{
  "id": "unique_snake_case_id",
  "display_name": "Official Common Name (Short Identifier)",
  "class": "colour | preservative | antioxidant | sweetener | thickener | flavour enhancer | glazing agent",
  "origin": "natural | synthetic | semi-synthetic",
  "tier": 1,
  "e_numbers": ["E100"],
  "ins_numbers": ["100"],
  "us_names": ["FD&C Name if applicable"],
  "synonyms": ["common chemical names", "spelling variants"],
  "reactions": ["urticaria", "anaphylaxis", "bronchospasm"],
  "relevant_groups": ["specific atopic or cross-reactive groups"],
  "related_foods": ["typical food matrices"],
  "rarity": "Concise summary of prevalence from literature",
  "description": "Original plain-language summary written by reviewer (never copied verbatim)",
  "weak_evidence_note": "Mandatory explanation for Tier 3 entries describing DBPCFC findings",
  "sources": [
    {
      "citation": "Author et al., Journal Name Year; Volume:Pages",
      "url": "https://doi.org/... or https://pmc.ncbi.nlm.nih.gov/..."
    }
  ],
  "reviewed_date": "YYYY-MM-DD"
}
```

### Step D: Check for Alias Collisions
The validator forbids any alias (E-number, US name, synonym) from appearing under more than one additive ID. If an alias is shared between multiple additives, disambiguate it or group related salts under a single parent entry (e.g. grouping all metabisulfites under `sulfites`).


## 5. Annual Review Protocol

The additive database must be audited at least once every calendar year.

1. **Verify Literature Updates**:
   - Check PubMed for newly published double-blind placebo-controlled challenge trials on Tier 3 additives.
   - Review anaphylaxis registries for new emerging excipients or additives.
2. **Review Regulatory Status**:
   - Check EU / FDA / Codex updates for changes in authorized food additive numbers or labelling thresholds.
3. **Update Date Stamp**:
   - Update `"last_reviewed": "YYYY-MM-DD"` at the root of `data/additive_warnings.json`.
   - Update the individual `"reviewed_date"` field for any updated records.


## 6. Validation & Tests

Run the built-in validator directly from the command line:

```bash
# Direct validation check
python3 -c "
import sys
sys.path.insert(0, 'src')
import additive_detector as ad
data = ad.load_additive_data(force_reload=True)
print(f'Validation SUCCESS: {len(data[\"additives\"])} additives loaded without errors.')
"
```

Run the complete automated test suite:

```bash
pytest tests/test_additive_warnings.py -v
```

This ensures:
- Unique IDs and zero alias collisions.
- Valid E-number syntax (`E` followed by 3–4 digits and optional suffix).
- Valid tier assignments (`1`, `2`, or `3`).
- Valid source citations with non-empty citation text.
- Negation handling and OCR misread healing performance.
- Zero impact on the existing ML allergen models.
