# Datacenter Sensor Schema Documentation

## Power Subsystem (10 sensors)

### pwr_utility_voltage_v
Incoming utility grid voltage in volts. Normal operating range ~400V (±5%). Values below 385V indicate brownout conditions. Values below 350V indicate critical undervoltage requiring ATS transfer.

### pwr_ats_state_mode
Automatic Transfer Switch state. 0 = normal (utility power), 1 = transferring, 2 = on battery/generator. Any non-zero value indicates power supply disruption.

### pwr_ups_load_pct
UPS load as percentage of rated capacity. Normal range 40-60%. Above 80% indicates overload risk. Above 90% is critical.

### pwr_ups_battery_soc
UPS battery state of charge (0-100%). Normal = 100% when on grid. Declining SoC with ATS=0 indicates battery degradation. On battery (ATS=2), declining SoC indicates discharge.

### pwr_ups_runtime_remaining_min
Estimated UPS battery runtime in minutes at current load. Normal ~15min. Below 5min is critical.

### pwr_rack_draw_kw
Total IT rack power draw in kilowatts. Correlates with CPU utilization. Normal ~5.9kW at average load.

### pwr_total_facility_kw
Total facility power consumption including cooling overhead. Normal ~12kW. PUE = total_facility / rack_draw.

### pwr_pdu_phase_a_current_a / pwr_pdu_phase_b_current_a / pwr_pdu_phase_c_current_a
PDU phase currents in amps. All three should be balanced (~33A each). Imbalance >15% suggests PDU branch failure.

## Thermal Subsystem (9 sensors)

### env_cold_aisle_temp_c
Cold aisle temperature in °C. Normal range 18-22°C. Above 23°C indicates cooling issue. Above 27°C is critical.

### env_hot_aisle_temp_c
Hot aisle temperature in °C. Normal range 30-36°C. Differential from cold aisle indicates cooling effectiveness.

### env_ambient_humidity_pct
Relative humidity percentage. Normal 40-55%. Above 65% risks condensation. Below 30% risks ESD.

### env_dew_point_c
Dew point temperature. Margin between cold aisle temp and dew point should be >5°C. Below 3°C risks condensation.

### mech_crac_fan_speed_rpm
CRAC unit fan speed in RPM. Normal ~1100 RPM. Decreasing speed with rising temps indicates fan bearing failure.

### mech_chilled_water_flow_gpm
Chilled water flow rate in gallons per minute. Normal ~100 GPM. Declining flow suggests pump failure or leak.

### mech_chw_supply_temp_c
Chilled water supply temperature. Normal 7-10°C. Rising supply temp indicates chiller underperformance.

### mech_chw_return_temp_c
Chilled water return temperature. Normal 14-18°C. High return temp indicates heat absorption is working.

### mech_chw_delta_t_c
Temperature differential between CHW return and supply. Normal 6-8°C. Above 8.5°C may indicate slow leak.

## Environmental Safety (3 sensors)

### env_leak_detection_zone_a / env_leak_detection_zone_b
Boolean water leak sensors. 0 = dry (normal), 1 = water detected. Both triggering = catastrophic leak.

### env_vesda_smoke_ppm
VESDA (Very Early Smoke Detection Apparatus) reading in parts per million. Normal <0.03 ppm. Above 0.05 ppm is pre-alarm. Above 0.15 ppm is alarm.

## Security (2 sensors)

### env_door_contact_mez
Mezzanine door contact sensor. 0 = closed (normal), 1 = open. After-hours opening is suspicious.

### env_door_contact_whitespace
White space (server room) door contact. 0 = closed, 1 = open. After-hours opening triggers security alert.

## IT Subsystem (5 sensors)

### it_cpu_utilization_pct
Average CPU utilization across all racks. Follows a diurnal pattern: ~21% overnight, ~65% business hours. Deviation from expected pattern indicates anomaly.

### it_network_ingress_mbps / it_network_egress_mbps
Network traffic in megabits per second. Ingress >> egress with high packet loss indicates DDoS. Both dropping indicates upstream failure.

### it_network_packet_loss_pct
Network packet loss rate. Normal <0.1%. Above 1% indicates network issues. Above 10% is critical.

### it_storage_io_mbps
Storage I/O throughput. Correlates with CPU load. Sudden drops may indicate storage array failure.
