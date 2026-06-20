# Datacenter Anomaly Catalog

## Power Anomalies

### PWR-001: Utility Grid Undervoltage
Severity: 2 (Critical). Grid voltage drops below 385V. ATS transfers to battery/generator. Physical correlation: pwr_utility_voltage_v drops, pwr_ats_state_mode changes to 1 or 2, pwr_ups_battery_soc begins declining.

### PWR-002: UPS Battery String Degradation
Severity: 1 (Warning). Battery SoC slowly declines while on grid power (ATS=0). Indicates aging or failing battery cells. Physical correlation: pwr_ups_battery_soc declining trend, pwr_ups_runtime_remaining_min decreasing.

### PWR-003: PDU Branch Silent Failure
Severity: 1 (Warning). One PDU phase current drops significantly while others compensate. Phase imbalance exceeds 15%. Physical correlation: one of pwr_pdu_phase_{a,b,c}_current_a drops, others rise.

### PWR-004: Generator Failure to Start
Severity: 3 (Emergency). During a grid failure, generator fails to start or stabilize. UPS is the only power source. Physical correlation: pwr_ats_state_mode = 2, voltage 270-350V, rapid battery discharge.

### PWR-005: Utility Brownout
Severity: 1 (Warning). Grid voltage sags to 365-388V but ATS does not transfer. Systems continue on utility with reduced voltage margin.

## Thermal Anomalies

### THERM-001: CRAC Fan Bearing Wear
Severity: 1 (Warning). CRAC fan speed drops below expected levels for the current thermal load. Cooling capacity is reduced. Physical correlation: mech_crac_fan_speed_rpm declining, env_cold_aisle_temp_c rising.

### THERM-002: Chilled Water Slow Leak
Severity: 2 (Critical). CHW flow rate gradually declines, causing increasing delta-T. May be accompanied by leak sensor activation. Physical correlation: mech_chilled_water_flow_gpm declining, mech_chw_delta_t_c increasing, env_leak_detection_zone_a/b may trigger.

### THERM-003: Cold Aisle Containment Breach
Severity: 1 (Warning). Hot air mixes into the cold aisle. Cold aisle temperature rises despite normal CRAC performance. Physical correlation: env_cold_aisle_temp_c rises, mech_crac_fan_speed_rpm at or above expected.

### THERM-004: High Humidity Excursion
Severity: 1 (Warning). Ambient humidity exceeds 65% or dew point margin falls below 3°C. Risk of condensation on cold surfaces.

### THERM-005: Chilled Water Supply Temp Rise
Severity: 1 (Warning). CHW supply temperature exceeds 12°C. Chiller plant may be underperforming or overloaded.

## IT Anomalies

### IT-001: DDoS Network Flood
Severity: 2 (Critical). Network ingress spikes above 900 Mbps with low egress ratio (asymmetric). Packet loss rises. Physical correlation: it_network_ingress_mbps spikes, feat_network_asymmetry drops below 0.4, it_network_packet_loss_pct rises.

### IT-002: CPU Runaway
Severity: 1 (Warning). CPU utilization significantly exceeds expected diurnal profile (>20% deviation). May indicate runaway process, crypto mining, or malware.

### IT-003: Network Brownout
Severity: 1 (Warning). Network ingress drops significantly with rising packet loss. Indicates upstream connectivity issue rather than local failure.

## Environmental Anomalies

### ENV-001: VESDA Fire Pre-Alarm
Severity: 2 (Critical). VESDA smoke detection reads above 0.05 ppm. Requires immediate investigation. Do not silence without visual verification.

### ENV-002: Unauthorized Physical Access
Severity: 1 (Warning). White space or mezzanine door opens during non-business hours. Verify personnel authorization.

### ENV-003: Catastrophic Water Leak
Severity: 3 (Emergency). Both water leak sensors trigger simultaneously. Indicates major CHW pipe failure or flooding.

## Cascade Anomalies

### CASC-001: Heat Cascade Event
Severity: 3 (Emergency). CRAC degradation combined with high IT load causes cascading thermal failure. Multiple thermal sensors exceed thresholds simultaneously.

### CASC-002: Power-Cooling Cascade
Severity: 3 (Emergency). Generator failure during peak load while cooling is already degraded. Compound failure with both power and thermal subsystems affected.

## Physical Correlation Rules

1. **Power-thermal coupling**: rack_draw_kw correlates with cpu_utilization_pct and cold_aisle_temp_c
2. **CHW thermodynamics**: chw_delta_t_c = chw_return_temp_c - chw_supply_temp_c. Increasing delta-T with decreasing flow indicates leak.
3. **Diurnal pattern**: CPU follows a predictable daily pattern. Deviation beyond ±20% is anomalous.
4. **Phase balance**: PDU phases should be balanced within 10%. Imbalance suggests branch circuit failure.
5. **Dew point safety**: cold_aisle_temp_c - dew_point_c must remain >5°C to prevent condensation.
