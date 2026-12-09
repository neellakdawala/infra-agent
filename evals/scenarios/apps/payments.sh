#!/bin/sh
echo "payments-svc starting"
echo "connecting to postgres at 10.0.3.14:5432"
sleep 1
echo "Error: connect ECONNREFUSED 10.0.3.14:5432" >&2
exit 1