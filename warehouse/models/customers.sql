select * exclude (Churn),
    (Churn = 'Yes')::integer as churned,
    case when tenure <= 12 then '00–12'
         when tenure <= 24 then '13–24'
         when tenure <= 48 then '25–48'
         else '49–72' end as tenure_band
from {{ source('ingestion', 'raw_customers') }}
