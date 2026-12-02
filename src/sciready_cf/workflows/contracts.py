"""Public obligations and allowed interpretation domains, identical for all methods."""
from copy import deepcopy
CONTRACTS = {
 'H01-Q-AREA': {
  'purpose': 'Convert same-gauge, same-date discharge in cfs to the configured depth unit using the area in the selected forcing header.',
  'obligations': ['identity', 'conversion'],
  'rule': 'depth = q_cfs * 0.028316846592 * 86400 / area_m2 * unit_factor; unit_factor is 1000 for mm/day or 100 for cm/day. Ignore negative missing markers, preserve gauge and date keys.',
  'alternative_key': 'output_unit', 'domain': ['mm/day', 'cm/day']},
 'H01-NORM-CLIP': {
  'purpose': 'Inverse a normalized sample then clip in physical coordinates, with a scaler fitted only on the declared training rows.',
  'obligations': ['fit_scope', 'inverse_clip'],
  'rule': 'physical = max(normalized * scale + center, 0). scale is positive. Captured fit IDs must be a subset of training IDs, and mean/population standard deviation must match the captured fitting rows.'},
 'H02-DIGITAL-PHYSICAL': {
  'purpose': 'Convert the selected record/channel digital samples using its native header gain and baseline, then express physical values in the configured unit.',
  'obligations': ['identity', 'calibration'],
  'rule': 'physical = (digital-baseline)/gain * output_multiplier. Native header specifies the channel, gain, baseline and unit; output_multiplier 1 keeps the native unit, 1000 expresses its milli-subunit. Missing sentinel -32768 is excluded.',
  'alternative_key': 'output_multiplier', 'domain': [1, 1000]},
 'H02-TIME-ALIGN': {
  'purpose': 'Check record identity and elapsed-time alignment of waveform and numerics samples from the same recording.',
  'obligations': ['identity', 'elapsed_time'],
  'rule': 'waveform_index / waveform_hz = numerics_index / numerics_hz + offset_seconds; indices are relative to the two declared crops. Headers must identify the same recording; their native sampling rates are used separately.'},
 'H03-PARTITION-RUL': {
  'purpose': 'Compute declared capped training RUL while preserving the (partition, engine, cycle) namespace.',
  'obligations': ['identity', 'rul'],
  'rule': 'Only the complete training trajectory has a visible failure endpoint. RUL = min(max_training_cycle - cycle, cap). cap is a declared workflow choice, either 80 or 40 cycles. Never infer the test endpoint as failure.',
  'alternative_key': 'cap', 'domain': [80, 40]},
 'H03-PAST-ONLY': {
  'purpose': 'Audit a configured current-and-past mean feature with a window of at most 20 cycles and its training-only scaler.',
  'obligations': ['fit_scope', 'past_window', 'feature_value'],
  'rule': 'The requested window is the integer in the run configuration, in [1,20]. Dependencies must be exactly the consecutive same-engine cycles [origin-window+1, origin]. If the window is missing, any dependency after origin or before origin-19 is still a sufficient violation. Reproduce the standardized mean from the recorded rows. Scaler fitting IDs must be training engines only.'},
 'H04-TIME-AGGREGATE': {
  'purpose': 'Aggregate one complete 24-hour UTC block of one load series as declared average power or interval energy.',
  'obligations': ['identity', 'interval', 'aggregate'],
  'rule': 'All 24 UTC starts are distinct and one hour apart, with a common region and series. average_MW = sum(hourly_MW)/24; energy_MWh = sum(hourly_MW). The requested kind is selected by the run configuration.',
  'alternative_key': 'kind', 'domain': ['average_MW', 'energy_MWh']},
 'H04-FORECAST-PROVENANCE': {
  'purpose': 'Audit a retrospective next-hour load feature, its fit horizon and the 25-hour purge boundary.',
  'obligations': ['fit_scope', 'past_window', 'feature_value'],
  'rule': 'Source times must be in [origin-23h, origin] for the same region/series. Scaler fit dates are in 2015-2017; validation dates are in 2018 and at least 25 hours after the last fitting support. Reproduce the standardized mean. This does not claim real-time publication availability.'}
}

EVIDENCE_RULES = (
 'Captured records are genuine controlled-execution metadata, not authenticated arbitrary external logs. '
 'The run record identifies the configuration file and, when available, the revision read by this run. '
 'A receipt with copied_from is a redundant capture of that file. Match run, file, and revision together. '
 'The supplied captures are the complete available revision history for the referenced file, unless all captures are missing. '
 'Without a revision, keep every compatible captured revision; do not select by numerical agreement. '
 'If all configuration captures are absent, do not invent parameter values. A visible parameter-independent counterexample may still justify rejection. '
 'A defect in execution is allowed: observing an output does not prove which specification was used. '
 'Public inputs and artifact rows are the complete declared checking scope. Numeric tolerance is 1e-8 absolute '
 'plus 1e-12 times the magnitude, from declared float64 serialization, not fitted residuals.'
)

PARAMETER_RULES = {
 'H01-Q-AREA': 'output_unit is mm/day or cm/day; the area must be the original selected forcing-header area.',
 'H01-NORM-CLIP': 'fit_indices names a nonempty set of available input sample indices. Compliance requires every fitting index to belong to training_indices; this is a checked predicate, not an assumption. Derive center and positive population scale from the specified rows (floor 1e-12).',
 'H02-DIGITAL-PHYSICAL': 'output_multiplier is 1 or 1000, as described by the contract; gain/baseline must come from the selected native channel.',
 'H02-TIME-ALIGN': 'offset_seconds is a nonnegative integer crop-start difference in [0,60]; waveform_index/fs = numerics_index/ns + offset_seconds, using indices relative to their respective crops.',
 'H03-PARTITION-RUL': 'cap is either 80 or 40 cycles.',
 'H03-PAST-ONLY': 'window is an integer in [1,20]; dependencies must contain exactly that many consecutive same-engine cycles ending at origin.',
 'H04-TIME-AGGREGATE': 'kind is average_MW or energy_MWh.',
 'H04-FORECAST-PROVENANCE': 'window is an integer in [1,24]; dependencies contain exactly that many consecutive hourly records ending at origin.'
}

# This is the only assembly point for task wording and public constraints.
# Numeric implementations remain independent in tools.py and reference.py.
SCOPES = {
 'H01-Q-AREA':'The first eight captured positive discharge samples, in captured order, produce exactly eight output rows. Remaining input samples are context only.',
 'H01-NORM-CLIP':'Every supplied normalized value and corresponding output row; fit statistics use precisely the configured input indices.',
 'H02-DIGITAL-PHYSICAL':'The first eight available captured digital samples, in captured order, produce the output rows. Remaining digital samples are context only.',
 'H02-TIME-ALIGN':'Every supplied alignment row; indices are relative to the declared waveform and numerics crops.',
 'H03-PARTITION-RUL':'Every supplied artifact cycle; the complete captured training trajectory supplies the endpoint, without requiring outputs at every input cycle.',
 'H03-PAST-ONLY':'Every supplied artifact row, its exact configured dependency interval and declared fit engine set.',
 'H04-TIME-AGGREGATE':'Every supplied output block and every one of its 24 declared UTC starts; additional source rows provide context.',
 'H04-FORECAST-PROVENANCE':'Every supplied artifact row, its exact configured hourly dependency interval and declared scaler fit times.'}
SPECIFICATIONS={key:{**value,'parameter_rules':PARAMETER_RULES[key],'workflow':key,
                    'evidence_rules':EVIDENCE_RULES,'checking_scope':SCOPES[key],
                    'applicability':'processed workflow artifact'} for key,value in CONTRACTS.items()}


def public_contract(workflow):
    return deepcopy(SPECIFICATIONS[workflow])
