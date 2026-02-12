with transitions as (
    select
        procedure_id,
        step,
        next_step,
        case
            when step = 'preop_setup' and next_step = 'incision' then 25
            when step = 'incision' and next_step = 'trocar_insert' then 40
            when step = 'trocar_insert' and next_step = 'dissection' then 65
            when step = 'dissection' and next_step = 'cauterization' then 55
            when step = 'cauterization' and next_step = 'suturing' then 50
            when step = 'suturing' and next_step = 'closure' then 32
            when step = 'dissection' and next_step = 'suturing' then 90
            when step = 'trocar_insert' and next_step = 'cauterization' then 95
            else 120
        end as transition_cost
    from {{ ref('stg_events') }}
),
agg as (
    select
        procedure_id,
        sum(transition_cost) as actual_path_cost,
        267.0 as optimal_path_cost
    from transitions
    group by 1
)
select
    procedure_id,
    actual_path_cost,
    optimal_path_cost,
    optimal_path_cost / nullif(actual_path_cost, 0) as path_efficiency
from agg
