select snapshot_id, Contract, tenure_band,
       count(*) as customers, sum(churned) as churners,
       avg(churned) as churn_share,
       sum(churned) / nullif(sum(sum(churned)) over (partition by snapshot_id), 0) as share_of_churn,
       sum(MonthlyCharges) as monthly_charges,
       sum(MonthlyCharges * churned) as churner_charges
from {{ ref('customers') }}
group by snapshot_id, Contract, tenure_band
