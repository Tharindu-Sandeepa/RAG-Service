#!/bin/bash
curl -f -s --max-time 5 http://localhost:${PORT:-8000}/health > /dev/null 2>&1
exit $?
