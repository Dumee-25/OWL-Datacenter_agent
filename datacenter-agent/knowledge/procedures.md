# Datacenter Remediation Procedures

## Power Anomalies

### PWR-001: Utility Grid Undervoltage — Remediation
1. Verify utility feed status with the power provider
2. Check ATS transfer logs for successful switchover
3. Monitor UPS battery SoC — calculate remaining runtime
4. If voltage doesn't recover within 5 minutes, prepare to shed non-critical load
5. Verify generator fuel level and readiness for extended outage
6. Notify datacenter manager if outage exceeds 10 minutes

### PWR-002: UPS Battery String Degradation — Remediation
1. Schedule battery health check with vendor
2. Review battery discharge test history
3. Monitor SoC trend — if declining >0.5%/hour, escalate to urgent
4. Order replacement battery strings
5. Plan maintenance window for battery swap (requires bypass mode)

### PWR-003: PDU Branch Silent Failure — Remediation
1. Identify which phase(s) have deviated from normal
2. Check PDU branch circuit breakers
3. Measure phase currents at the PDU panel
4. Redistribute load if one phase has failed
5. Schedule PDU maintenance for the affected branch

### PWR-004: Generator Failure to Start — Remediation
1. CRITICAL: UPS is the only power source — monitor battery SoC closely
2. Attempt manual generator start immediately
3. Check generator fuel level, oil pressure, and coolant
4. Verify generator starter motor and battery
5. Begin emergency load shedding to extend UPS runtime
6. Contact emergency generator rental service

### PWR-005: Utility Brownout — Remediation
1. Monitor voltage trend — brownout may deepen to undervoltage
2. Check UPS input voltage window settings
3. Verify UPS is compensating (check output voltage)
4. Prepare for possible ATS transfer if voltage continues to drop

## Thermal Anomalies

### THERM-001: CRAC Fan Bearing Wear — Remediation
1. Listen for unusual noise from CRAC unit fan
2. Check CRAC fan vibration sensors if available
3. Monitor cold aisle temperature trend
4. Schedule CRAC fan bearing replacement
5. If backup CRAC available, switch cooling load

### THERM-002: Chilled Water Slow Leak — Remediation
1. Inspect raised floor and CHW piping for visible water
2. Check leak detection sensor locations (Zone A, Zone B)
3. Monitor CHW flow rate and makeup water consumption
4. If leak confirmed, isolate affected pipe section
5. Contact mechanical contractor for repair
6. Ensure standby cooling is activated

### THERM-003: Cold Aisle Containment Breach — Remediation
1. Inspect cold aisle containment panels and curtains
2. Check for open blanking panels in racks
3. Verify CRAC discharge direction
4. Seal any gaps in containment system
5. Increase CRAC fan speed temporarily to compensate

### THERM-004: High Humidity Excursion — Remediation
1. Check humidifier/dehumidifier setpoints
2. Verify CRAC unit dehumidification mode
3. Monitor dew point margin — if <3°C, shut down floor-level equipment
4. Check for external air infiltration (doors, seals)

### THERM-005: Chilled Water Supply Temp Rise — Remediation
1. Check chiller plant status (all chillers running?)
2. Verify condenser water temperature
3. Check cooling tower fan status
4. If chiller underperforming, switch to standby chiller
5. Reduce cooling load by raising cold aisle setpoint slightly

## IT Anomalies

### IT-001: DDoS Network Flood — Remediation
1. Activate upstream DDoS mitigation (scrubbing center)
2. Identify attack traffic pattern (source IPs, protocols)
3. Apply firewall rules to block attack vectors
4. Monitor bandwidth utilization and packet loss
5. Contact ISP for transit-level filtering if needed

### IT-002: CPU Runaway — Remediation
1. Identify which servers/VMs have elevated CPU
2. Check for runaway processes (top/htop)
3. Verify no unauthorized crypto mining or malware
4. Kill runaway processes if identified
5. Check if workload spike is legitimate (batch job, deployment)

### IT-003: Network Brownout — Remediation
1. Check upstream router and switch status
2. Verify ISP link health (ping, traceroute)
3. Check for fiber damage or SFP failures
4. Switch to redundant network path if available
5. Contact ISP for link status

## Environmental Anomalies

### ENV-001: VESDA Fire Pre-Alarm — Remediation
1. DO NOT silence alarm without visual investigation
2. Dispatch personnel to check for smoke source
3. Check VESDA sampling pipe for obstructions
4. If smoke confirmed, activate fire suppression protocol
5. If false alarm, check VESDA calibration and air filter

### ENV-002: Unauthorized Physical Access — Remediation
1. Review access control logs for badge identity
2. Contact security team to verify personnel
3. Check camera footage at the accessed door
4. If unauthorized, dispatch security immediately
5. Lock out badge if necessary

### ENV-003: Catastrophic Water Leak — Remediation
1. EMERGENCY: Begin emergency shutdown of affected racks
2. Cut CHW supply to the affected zone immediately
3. Deploy water extraction equipment
4. Move portable equipment away from water
5. Contact emergency plumbing service
6. Document damage for insurance

## Cascade Anomalies

### CASC-001: Heat Cascade Event — Remediation
1. EMERGENCY: Begin load shedding immediately
2. Maximize all available cooling capacity
3. Open datacenter doors for emergency ventilation (if clean)
4. Shut down non-critical systems to reduce heat generation
5. Monitor hot aisle temperature — if >45°C, begin orderly shutdown

### CASC-002: Power-Cooling Cascade — Remediation
1. EMERGENCY: This is a dual-system failure
2. Prioritize restoring power (generator or grid)
3. If power restored, verify cooling restarts automatically
4. If power not restored within UPS runtime, begin orderly shutdown
5. Contact all stakeholders — this is a potential total outage event
