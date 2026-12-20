-- Standard SQL. One row per adult with eligible LDL-C and usable covariates.
-- Run only in the C2025Q4R6 Controlled Tier workspace. Results are individual-level.
-- CDR project, dataset, and CDR-specific columns are documented at
-- https://support.researchallofus.org/hc/en-us/articles/360033200232-Data-Dictionaries
-- https://docs.google.com/spreadsheets/d/1GKvrdnvOfzFW4yFveJL__c5mlZk_y6o7Pn8-8DZyYWs/edit#gid=1815943286
-- This is the pilot's implementation of the latest-measurement design in
-- https://doi.org/10.1038/s41586-023-06957-x. The fixed code list, tie resolution,
-- and exposure-window rules below are pilot choices.
WITH eligible_measurements AS (
  SELECT
    measurement.person_id,
    measurement.measurement_date,
    -- LDL-C mmol/L to mg/dL: https://www.ncbi.nlm.nih.gov/sites/books/NBK83505/
    CASE units.concept_code
      WHEN 'mg/dL' THEN measurement.value_as_number
      WHEN 'mmol/L' THEN measurement.value_as_number * 38.67
    END AS ldl_mg_dl
  FROM `wb-silky-artichoke-2408.C2025Q4R6.measurement` AS measurement
  JOIN `wb-silky-artichoke-2408.C2025Q4R6.concept` AS assay
    ON assay.concept_id = measurement.measurement_concept_id
  JOIN `wb-silky-artichoke-2408.C2025Q4R6.concept` AS units
    ON units.concept_id = measurement.unit_concept_id
  WHERE assay.vocabulary_id = 'LOINC'
    AND units.vocabulary_id = 'UCUM'
    AND (
      (assay.concept_code IN ('2089-1', '13457-7', '18262-6') AND units.concept_code = 'mg/dL')
      OR (assay.concept_code IN ('22748-8', '39469-2', '69419-0') AND units.concept_code = 'mmol/L')
    )
    -- Null/zero denotes unspecified. OMOP concept 4172703 explicitly denotes equality:
    -- https://athena.ohdsi.org/search-terms/terms/4172703
    AND COALESCE(measurement.operator_concept_id, 0) IN (0, 4172703)
    AND measurement.measurement_date IS NOT NULL
    AND measurement.value_as_number > 0
    AND NOT IS_INF(measurement.value_as_number)
    AND NOT IS_NAN(measurement.value_as_number)
),
latest_day AS (
  SELECT *
  FROM eligible_measurements
  QUALIFY measurement_date = MAX(measurement_date) OVER (PARTITION BY person_id)
),
index_measurement AS (
  -- Exactly one median across all eligible records on the latest calendar date.
  SELECT DISTINCT
    person_id,
    measurement_date,
    PERCENTILE_CONT(ldl_mg_dl, 0.5) OVER (PARTITION BY person_id) AS ldl_mg_dl,
    COUNT(*) OVER (PARTITION BY person_id) AS same_day_measurements
  FROM latest_day
),
statin_ingredients AS (
  -- Seven contemporary statins. RXCUIs checked against NCBI dbGaP Table 3
  -- https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/GetPdf.cgi?id=phd004990.1
  SELECT concept_id, concept_code
  FROM `wb-silky-artichoke-2408.C2025Q4R6.concept`
  WHERE vocabulary_id = 'RxNorm'
    AND concept_class_id = 'Ingredient'
    AND standard_concept = 'S'
    AND invalid_reason IS NULL
    AND concept_code IN ('83367', '41127', '6472', '861634', '42463', '301542', '36567')
),
statin_products AS (
  -- concept_ancestor includes standard products containing these ingredients
  -- (including combinations). Explicitly allow ingredient-level exposures.
  SELECT concept_id AS drug_concept_id FROM statin_ingredients
  UNION DISTINCT
  SELECT ancestry.descendant_concept_id
  FROM `wb-silky-artichoke-2408.C2025Q4R6.concept_ancestor` AS ancestry
  JOIN statin_ingredients ON ancestry.ancestor_concept_id = statin_ingredients.concept_id
),
statin_windows AS (
  SELECT
    exposure.person_id,
    exposure.drug_exposure_start_date AS start_date,
    CASE
      WHEN exposure.drug_exposure_end_date > exposure.drug_exposure_start_date
        THEN exposure.drug_exposure_end_date
      WHEN exposure.days_supply > 0
        THEN DATE_ADD(exposure.drug_exposure_start_date, INTERVAL (exposure.days_supply - 1) DAY)
      ELSE exposure.drug_exposure_start_date
    END AS end_date
  FROM `wb-silky-artichoke-2408.C2025Q4R6.drug_exposure` AS exposure
  JOIN statin_products USING (drug_concept_id)
  WHERE exposure.drug_exposure_start_date IS NOT NULL
    AND (
      exposure.drug_exposure_end_date IS NULL
      OR exposure.drug_exposure_end_date >= exposure.drug_exposure_start_date
    )
),
treated_at_measurement AS (
  SELECT DISTINCT index_measurement.person_id
  FROM index_measurement
  JOIN statin_windows USING (person_id)
  WHERE index_measurement.measurement_date BETWEEN statin_windows.start_date AND statin_windows.end_date
),
demographics AS (
  SELECT
    person.person_id,
    DATE(person.birth_datetime) AS birth_date,
    CASE LOWER(sex.concept_name) WHEN 'female' THEN 0 WHEN 'male' THEN 1 END AS sex_binary
  FROM `wb-silky-artichoke-2408.C2025Q4R6.person` AS person
  JOIN `wb-silky-artichoke-2408.C2025Q4R6.concept` AS sex
    ON sex.concept_id = person.sex_at_birth_concept_id
),
pilot_measurements AS (
  SELECT
    index_measurement.person_id,
    -- The continuous age covariate can be just under 18 on the 18th birthday.
    DATE_DIFF(measurement_date, birth_date, DAY) / 365.2425 AS age_at_ldl,
    sex_binary,
    -- Statin adjustment follows the cited TOPMed method https://doi.org/10.1038/s41467-022-33510-7
    IF(treated.person_id IS NULL, ldl_mg_dl, ldl_mg_dl / 0.7) AS ldl_adjusted_mg_dl,
    measurement_date AS index_date,
    ldl_mg_dl AS measured_ldl_mg_dl,
    same_day_measurements,
    treated.person_id IS NOT NULL AS recorded_active_statin,
    measurement_date >= DATE_ADD(birth_date, INTERVAL 18 YEAR) AS adult_at_ldl
  FROM index_measurement
  JOIN demographics USING (person_id)
  LEFT JOIN treated_at_measurement AS treated USING (person_id)
)
SELECT *
FROM pilot_measurements
WHERE adult_at_ldl
  AND sex_binary IS NOT NULL
  AND IF(
    (SELECT COUNT(DISTINCT concept_code) FROM statin_ingredients) = 7,
    TRUE,
    ERROR('The frozen CDR vocabulary must resolve all seven statin ingredients before adjustment.')
  )
