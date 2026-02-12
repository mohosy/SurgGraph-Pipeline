select
    procedure_id,
    any_value(surgeon_id) as surgeon_id,
    any_value(demographic_sex) as demographic_sex,
    any_value(age_bucket) as age_bucket,
    count(*) as events,
    avg(force_newtons) as avg_force_newtons,
    max(force_newtons) as max_force_newtons,
    avg(heart_rate) as avg_heart_rate,
    avg(instrument_velocity) as avg_instrument_velocity,
    avg(case when is_anomaly = 1 then 1 else 0 end) as anomaly_rate,
    avg(processing_latency_ms) as avg_latency_ms
from {{ ref('stg_events') }}
group by 1
