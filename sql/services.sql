select InternetService, TechSupport, count(*) as customers, sum(churned) as churners,
       avg(churned) as churn_rate, avg(MonthlyCharges) as monthly_charge
from population group by InternetService, TechSupport order by customers desc
