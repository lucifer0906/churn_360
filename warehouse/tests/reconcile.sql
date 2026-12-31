with totals as (
    select snapshot_id, count(distinct customerID) as customers, sum(churned) as churners
    from {{ ref('customers') }} group by snapshot_id
)
select snapshot_id from {{ ref('segments') }} s join totals t using(snapshot_id)
group by snapshot_id, t.customers, t.churners
having sum(s.customers) <> t.customers or sum(s.churners) <> t.churners
