# Context from the analyst's earlier work (HW#1, HW#2, PBL#1)

IMPORTANT: Everything below is the analyst's PRIOR WORK. Treat the numbers as CLAIMS TO BE VERIFIED
against the dataset, never as facts. If you quote one, recompute it from the data first.

## HW#1 recommendation (as written by the analyst)
1. Pivot to "Parity-First Routing": require equal education (EduMatch == True) and an age gap <= 3 years.
2. Target "Power Peers" for acquisition: degreed women aged 28-32 and men aged 31-35; stop marketing to
   high-disparity seekers (e.g. men 40+ seeking 20-somethings).
3. Claimed missing information: geographic distance, platform telemetry (chat volume, response time),
   dealbreakers (debt, divorce history, desire for children).
4. Claimed counter-argument: market thinning. Strict parity supposedly removes ~82.4% of potential matches.
5. Claimed risk: revenue cannibalisation of VIP clients who pay for asymmetric matches.
Claimed model coefficients (from HW#1 logistic regression, unverified here): education parity about +2.01
log-odds, age gap about -1.16, income about +0.0368 per unit. Claimed >80% failure rate for high-disparity seekers.

## PBL#1 proposed database (a DESIGN only - these tables are NOT populated)
Members(member_id, gender, age, education_level, annual_income_krw, city_district, membership_tier,
        acquisition_channel, cac_cost_krw, fee_paid_krw)
Member_Preferences(wants_children, accepts_divorce, debt_disclosure, marriage_timeline, max_age_gap_pref, max_distance_km)
Matches(match_id, male_member_id, female_member_id, match_date, edu_parity, age_gap, distance_km, match_status)
Interaction_History(chat_message_count, avg_response_mins, first_date_occurred, rejection_reason, counselor_notes)
None of these tables or fields exist in the data that the agent can query. The ONLY queryable data is the
couple-level file Marriage_Data.xlsx (one row per couple).
