import io
import json
import re
from typing import Dict, Any, Optional
from datetime import datetime

# Import reportlab components
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

def format_pdf_timestamp(ts_str: str) -> str:
    if not ts_str:
        return ""
    try:
        ts_str = ts_str.replace("Z", "")
        if "T" in ts_str:
            parts = ts_str.split("T")
            date_part = parts[0]
            time_part = parts[1].split(".")[0]
            return f"{date_part} {time_part} UTC"
        else:
            if "." in ts_str:
                ts_str = ts_str.split(".")[0]
            if "UTC" not in ts_str:
                return f"{ts_str} UTC"
            return ts_str
    except Exception:
        return ts_str

def markdown_to_reportlab(text: str) -> str:
    if not text:
        return ""
    # Escape standard XML characters first
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    
    # Bold
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'__(.*?)__', r'<b>\1</b>', text)
    
    # Italic
    text = re.sub(r'\*(.*?)\*', r'<i>\1</i>', text)
    text = re.sub(r'_(.*?)_', r'<i>\1</i>', text)
    
    # Code blocks or inline code
    text = re.sub(r'`(.*?)`', r'<font name="Courier" size="9">\1</font>', text)
    
    # Convert bullet points
    lines = text.split("\n")
    processed_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- ") or stripped.startswith("* "):
            line = "&nbsp;&nbsp;• " + stripped[2:]
        processed_lines.append(line)
    
    text = "<br/>".join(processed_lines)
    return text

class PDFReportGenerator:
    """
    Generates high-fidelity PDF reports for datacenter monitoring.
    Uses reportlab Flowables (Platypus) to build clean, professional PDF vectors.
    """

    @staticmethod
    def generate_rca_report(event: Dict[str, Any]) -> bytes:
        """
        Generate a Root Cause Analysis (RCA) PDF report for a resolved or active alert.
        Returns the PDF as raw bytes.
        """
        buffer = io.BytesIO()
        
        # Setup document margins and geometry
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=0.5 * inch,
            leftMargin=0.5 * inch,
            topMargin=0.5 * inch,
            bottomMargin=0.5 * inch
        )
        
        # Styles
        styles = getSampleStyleSheet()
        
        # Custom premium palette
        PRIMARY_COLOR = colors.HexColor("#0f172a")    # Slate 900
        SECONDARY_COLOR = colors.HexColor("#3b82f6")  # Apple blue (#0a84ff) / Tailwind blue
        TEXT_DARK = colors.HexColor("#334155")        # Slate 700
        BG_LIGHT = colors.HexColor("#f8fafc")         # Slate 50
        BORDER_COLOR = colors.HexColor("#e2e8f0")     # Slate 200
        
        # Custom typography styles
        title_style = ParagraphStyle(
            'DocTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=22,
            leading=26,
            textColor=PRIMARY_COLOR,
            spaceAfter=4
        )
        
        subtitle_style = ParagraphStyle(
            'DocSubTitle',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=10,
            leading=12,
            textColor=SECONDARY_COLOR,
            spaceAfter=15,
            textTransform='uppercase'
        )
        
        h2_style = ParagraphStyle(
            'SectionHeader',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=14,
            leading=18,
            textColor=PRIMARY_COLOR,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True
        )
        
        body_style = ParagraphStyle(
            'BodyTextCustom',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=TEXT_DARK,
            spaceAfter=8
        )

        bold_label_style = ParagraphStyle(
            'BoldLabel',
            parent=body_style,
            fontName='Helvetica-Bold',
            textColor=PRIMARY_COLOR
        )
        
        callout_style = ParagraphStyle(
            'CalloutText',
            parent=body_style,
            fontName='Helvetica-Oblique',
            fontSize=10,
            leading=14,
            textColor=PRIMARY_COLOR
        )
        
        meta_label_style = ParagraphStyle(
            'MetaLabel',
            parent=body_style,
            fontName='Helvetica-Bold',
            textColor=PRIMARY_COLOR,
            fontSize=9
        )
        
        meta_val_style = ParagraphStyle(
            'MetaValue',
            parent=body_style,
            fontName='Helvetica',
            fontSize=9,
            textColor=TEXT_DARK
        )
        
        story = []
        
        # 1. Header Section
        story.append(Paragraph("INCIDENT ROOT CAUSE ANALYSIS", title_style))
        story.append(Paragraph(f"Datacenter Incident Report | OWL AI Assistant", subtitle_style))
        
        # Divider Line
        divider = Table([[""]], colWidths=[7.5 * inch])
        divider.setStyle(TableStyle([
            ('LINEABOVE', (0, 0), (-1, -1), 1.5, SECONDARY_COLOR),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
            ('TOPPADDING', (0, 0), (-1, -1), 0),
        ]))
        story.append(divider)
        story.append(Spacer(1, 10))
        
        # 2. Metadata Table
        # Format variables
        anomaly_id = event.get("anomaly_id", "N/A")
        subsystem = event.get("subsystem", "N/A")
        anomaly_name = event.get("anomaly_name", "N/A")
        severity_val = event.get("severity", 1)
        severity_label = f"Level {severity_val} - "
        if severity_val >= 4:
            severity_label += "Critical"
        elif severity_val == 3:
            severity_label += "Warning"
        else:
            severity_label += "Info"
            
        confidence = f"{event.get('confidence', 0.0) * 100:.1f}%"
        timestamp = format_pdf_timestamp(event.get("timestamp_utc", ""))
        if not timestamp:
            timestamp = format_pdf_timestamp(datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"))
        
        duration = event.get("duration_seconds")
        duration_str = f"{duration:.1f} seconds" if duration else "Active / Ongoing"
        
        meta_data = [
            [
                Paragraph("Anomaly ID:", meta_label_style),
                Paragraph(anomaly_id, meta_val_style),
                Paragraph("Subsystem:", meta_label_style),
                Paragraph(subsystem, meta_val_style),
            ],
            [
                Paragraph("Incident Name:", meta_label_style),
                Paragraph(anomaly_name, meta_val_style),
                Paragraph("Timestamp:", meta_label_style),
                Paragraph(timestamp, meta_val_style),
            ],
            [
                Paragraph("Severity:", meta_label_style),
                Paragraph(severity_label, meta_val_style),
                Paragraph("Duration:", meta_label_style),
                Paragraph(duration_str, meta_val_style),
            ],
            [
                Paragraph("Detection Confidence:", meta_label_style),
                Paragraph(confidence, meta_val_style),
                Paragraph("Report Generated:", meta_label_style),
                Paragraph(format_pdf_timestamp(datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")), meta_val_style),
            ]
        ]
        
        meta_table = Table(meta_data, colWidths=[1.8 * inch, 1.95 * inch, 1.8 * inch, 1.95 * inch])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), BG_LIGHT),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOX', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 15))
        
        # 3. AI Explanation & Root Cause Analysis
        story.append(Paragraph("1. Technical Summary & Diagnostic Analysis", h2_style))
        explanation_raw = event.get("explanation", "No diagnostic summary available for this event.")
        explanation_text = markdown_to_reportlab(explanation_raw)
        
        # Callout block for explanation
        explanation_para = Paragraph(explanation_text, callout_style)
        callout_table = Table([[explanation_para]], colWidths=[7.5 * inch])
        callout_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), BG_LIGHT),
            ('BOX', (0, 0), (-1, -1), 1.0, BORDER_COLOR),
            ('LINELEFT', (0, 0), (-1, -1), 4.0, SECONDARY_COLOR),  # Blue left border bar
            ('TOPPADDING', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
            ('LEFTPADDING', (0, 0), (-1, -1), 12),
            ('RIGHTPADDING', (0, 0), (-1, -1), 12),
        ]))
        story.append(callout_table)
        story.append(Spacer(1, 15))
        
        # 4. Contributing Telemetry Signals
        story.append(Paragraph("2. Contributing Telemetry Signals", h2_style))
        story.append(Paragraph(
            "The following anomaly detectors flagged unexpected signals in the datacenter's telemetry stream:",
            body_style
        ))
        
        # Parse sensors list
        sensors_raw = event.get("contributing_sensors", "[]")
        if isinstance(sensors_raw, str):
            try:
                sensors_list = json.loads(sensors_raw)
            except Exception:
                sensors_list = [sensors_raw]
        else:
            sensors_list = list(sensors_raw)
            
        if not sensors_list:
            story.append(Paragraph("• No specific telemetry sensors highlighted.", body_style))
        else:
            # Table of sensors
            sensor_headers = [
                Paragraph("Sensor Key", bold_label_style),
                Paragraph("Description", bold_label_style),
                Paragraph("Subsystem", bold_label_style)
            ]
            sensor_table_rows = [sensor_headers]
            
            # Simple sensor lookup map
            sensor_desc_map = {
                "pwr_utility_voltage_v": "Incoming utility grid voltage",
                "pwr_ats_state_mode": "ATS state mode (0=normal, 1=transfer)",
                "pwr_ups_load_pct": "UPS load percentage",
                "pwr_ups_battery_soc": "UPS battery State of Charge",
                "pwr_ups_runtime_remaining_min": "UPS remaining runtime in minutes",
                "pwr_rack_draw_kw": "Total rack power draw",
                "pwr_total_facility_kw": "Total facility power draw",
                "env_cold_aisle_temp_c": "Cold aisle temperature",
                "env_hot_aisle_temp_c": "Hot aisle temperature",
                "env_ambient_humidity_pct": "Ambient relative humidity",
                "mech_crac_fan_speed_rpm": "CRAC fan speed in RPM",
                "mech_chilled_water_flow_gpm": "Chilled water flow rate in GPM",
                "mech_chw_supply_temp_c": "Chilled water supply temperature",
                "mech_chw_return_temp_c": "Chilled water return temperature",
                "it_cpu_utilization_pct": "IT infrastructure CPU utilization",
                "it_network_ingress_mbps": "IT network ingress traffic",
                "it_network_egress_mbps": "IT network egress traffic",
                "it_network_packet_loss_pct": "Network packet loss rate",
            }
            
            for sensor in sensors_list:
                desc = sensor_desc_map.get(sensor, "Active telemetry signal sensor")
                sub = sensor.split("_")[0].upper()
                sensor_table_rows.append([
                    Paragraph(sensor, body_style),
                    Paragraph(desc, body_style),
                    Paragraph(sub, body_style)
                ])
                
            sensor_table = Table(sensor_table_rows, colWidths=[2.5 * inch, 3.8 * inch, 1.2 * inch])
            sensor_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), BORDER_COLOR),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('BOX', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(sensor_table)
            
        story.append(Spacer(1, 15))
        
        # 5. SOP & Remediations Checklist
        story.append(Paragraph("3. Standard Operations Protocol (SOP) Reference", h2_style))
        story.append(Paragraph(
            "Pursuant to Tier III datacenter guidelines, the active operator should verify the following containment checks:",
            body_style
        ))
        
        sop_items = [
            "Verify secondary redundant paths (A/B power feeds, secondary CRAC chillers) are fully functional.",
            "Compare local sensor readings against standard operational baselines to verify sensor calibration.",
            "Log diagnostic timeline events, active alarm clearances, and operator manual interventions.",
            "If severity escalates above Level 4, notify the Shift Operations Manager and the Facility Engineering Team."
        ]
        
        for item in sop_items:
            story.append(Paragraph(f"• {item}", body_style))
            
        # Footer branding signature
        story.append(Spacer(1, 20))
        branding_data = [[
            Paragraph("Report generated securely by OWL AI Assistant.", ParagraphStyle('Brand', parent=body_style, fontSize=8, textColor=colors.gray)),
            Paragraph(f"Document Ref ID: {event.get('id', 'N/A')}", ParagraphStyle('Ref', parent=body_style, alignment=TA_RIGHT, fontSize=8, textColor=colors.gray))
        ]]
        branding_table = Table(branding_data, colWidths=[3.75 * inch, 3.75 * inch])
        branding_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (0, 0), 'LEFT'),
            ('ALIGN', (1, 0), (1, 0), 'RIGHT'),
            ('LINEABOVE', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(branding_table)

        # Build the PDF
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        return pdf_bytes

    @staticmethod
    async def generate_summary_report(event_store: Any, subsystem: Optional[str] = None) -> bytes:
        """
        Generate a comprehensive Operations and Trend PDF report.
        Queries the database for historical statistics, recent telemetry,
        and incident logs. Returns PDF bytes.
        """
        buffer = io.BytesIO()
        
        # Setup document geometry
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=0.5 * inch,
            leftMargin=0.5 * inch,
            topMargin=0.5 * inch,
            bottomMargin=0.5 * inch
        )
        
        styles = getSampleStyleSheet()
        PRIMARY_COLOR = colors.HexColor("#0f172a")    # Slate 900
        SECONDARY_COLOR = colors.HexColor("#10b981")  # Emerald 500 (Operations theme)
        TEXT_DARK = colors.HexColor("#334155")        # Slate 700
        BG_LIGHT = colors.HexColor("#f8fafc")         # Slate 50
        BORDER_COLOR = colors.HexColor("#e2e8f0")     # Slate 200
        
        # Typography
        title_style = ParagraphStyle(
            'DocTitleSummary',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=22,
            leading=26,
            textColor=PRIMARY_COLOR,
            spaceAfter=4
        )
        
        subtitle_style = ParagraphStyle(
            'DocSubTitleSummary',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=10,
            leading=12,
            textColor=SECONDARY_COLOR,
            spaceAfter=15,
            textTransform='uppercase'
        )
        
        h2_style = ParagraphStyle(
            'SectionHeaderSummary',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=13,
            leading=16,
            textColor=PRIMARY_COLOR,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True
        )
        
        body_style = ParagraphStyle(
            'BodyTextSummary',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9.5,
            leading=13,
            textColor=TEXT_DARK,
            spaceAfter=6
        )

        bold_label_style = ParagraphStyle(
            'BoldLabelSummary',
            parent=body_style,
            fontName='Helvetica-Bold',
            textColor=PRIMARY_COLOR
        )
        
        meta_label_style = ParagraphStyle(
            'MetaLabelSummary',
            parent=body_style,
            fontName='Helvetica-Bold',
            textColor=PRIMARY_COLOR,
            fontSize=9
        )
        
        meta_val_style = ParagraphStyle(
            'MetaValueSummary',
            parent=body_style,
            fontName='Helvetica',
            fontSize=9,
            textColor=TEXT_DARK
        )

        story = []
        
        # 1. Header
        subsys_label = f"Subsystem: {subsystem.upper()}" if subsystem else "All Subsystems"
        story.append(Paragraph("DATACENTER OPERATIONS SUMMARY", title_style))
        story.append(Paragraph(f"{subsys_label} | OWL Operations & Trend Report", subtitle_style))
        
        # Divider Line
        divider = Table([[""]], colWidths=[7.5 * inch])
        divider.setStyle(TableStyle([
            ('LINEABOVE', (0, 0), (-1, -1), 1.5, SECONDARY_COLOR),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
            ('TOPPADDING', (0, 0), (-1, -1), 0),
        ]))
        story.append(divider)
        story.append(Spacer(1, 10))

        # Fetch database aggregates
        try:
            stats = await event_store.get_anomaly_stats()
            snapshots = await event_store.get_recent_sensor_snapshots(limit=100)
            if subsystem:
                recent_events = await event_store.get_events_by_subsystem(subsystem.upper(), limit=5)
            else:
                recent_events = await event_store.get_recent_events(limit=5)
        except Exception as e:
            stats = {}
            snapshots = []
            recent_events = []
            print(f"[PDFReportGenerator] Error loading SQL summary data: {e}")

        # Compute moving averages
        avg_data = {}
        target_keys = [
            "env_cold_aisle_temp_c", "mech_crac_fan_speed_rpm", "pwr_ups_load_pct",
            "pwr_total_facility_kw", "it_cpu_utilization_pct", "it_network_packet_loss_pct"
        ]
        
        sums = {k: 0.0 for k in target_keys}
        counts = {k: 0 for k in target_keys}
        
        for snap in snapshots:
            for k in target_keys:
                if k in snap:
                    try:
                        sums[k] += float(snap[k])
                        counts[k] += 1
                    except (ValueError, TypeError):
                        pass
                        
        for k in target_keys:
            if counts[k] > 0:
                avg_data[k] = sums[k] / counts[k]
            else:
                avg_data[k] = None

        # 2. General Stats Summary Block
        total_anomalies = stats.get("total_events", 0)
        time_window = "No snapshots available"
        if snapshots:
            first_time = format_pdf_timestamp(snapshots[0].get("timestamp_utc", ""))
            last_time = format_pdf_timestamp(snapshots[-1].get("timestamp_utc", ""))
            time_window = f"{first_time} to {last_time} ({len(snapshots)} snapshots)"

        meta_data = [
            [
                Paragraph("Time Window:", meta_label_style),
                Paragraph(time_window, meta_val_style),
                Paragraph("Total Incidents (DB):", meta_label_style),
                Paragraph(str(total_anomalies), meta_val_style),
            ],
            [
                Paragraph("Report Type:", meta_label_style),
                Paragraph("Moving Trend & Performance", meta_val_style),
                Paragraph("Generated UTC:", meta_label_style),
                Paragraph(format_pdf_timestamp(datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")), meta_val_style),
            ]
        ]
        
        meta_table = Table(meta_data, colWidths=[1.8 * inch, 2.3 * inch, 1.6 * inch, 1.8 * inch])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), BG_LIGHT),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOX', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 10))

        # 3. Telemetry Trends Section
        story.append(Paragraph("1. Telemetry Trends & Baseline Analysis (Last 100 Ticks)", h2_style))
        story.append(Paragraph(
            "Moving averages calculated from telemetry snapshots compared against baseline design thresholds:",
            body_style
        ))

        # Build Trend Table
        trend_headers = [
            Paragraph("Sensor Metric", bold_label_style),
            Paragraph("Moving Avg Value", bold_label_style),
            Paragraph("Design Baseline", bold_label_style),
            Paragraph("Status", bold_label_style)
        ]
        trend_rows = [trend_headers]

        # Helper to generate status paragraph
        def get_status_para(is_nominal: bool) -> Paragraph:
            text = "NOMINAL" if is_nominal else "DEGRADED"
            color = "#10b981" if is_nominal else "#ef4444"
            return Paragraph(f"<font color='{color}'><b>{text}</b></font>", body_style)

        # Cold Aisle Temp
        cat_avg = avg_data.get("env_cold_aisle_temp_c")
        cat_val = f"{cat_avg:.2f} °C" if cat_avg is not None else "N/A"
        cat_status = get_status_para(cat_avg is None or (18.0 <= cat_avg <= 22.0))
        trend_rows.append([Paragraph("Cold Aisle Temperature", body_style), Paragraph(cat_val, body_style), Paragraph("18.0 - 22.0 °C", body_style), cat_status])

        # CRAC Fan RPM
        rpm_avg = avg_data.get("mech_crac_fan_speed_rpm")
        rpm_val = f"{rpm_avg:.1f} RPM" if rpm_avg is not None else "N/A"
        rpm_status = get_status_para(rpm_avg is None or (1000.0 <= rpm_avg <= 1200.0))
        trend_rows.append([Paragraph("CRAC Fan Speed", body_style), Paragraph(rpm_val, body_style), Paragraph("1000 - 1200 RPM", body_style), rpm_status])

        # UPS Load
        load_avg = avg_data.get("pwr_ups_load_pct")
        load_val = f"{load_avg:.1f} %" if load_avg is not None else "N/A"
        load_status = get_status_para(load_avg is None or (load_avg <= 60.0))
        trend_rows.append([Paragraph("UPS Battery Load %", body_style), Paragraph(load_val, body_style), Paragraph("40.0 - 60.0 %", body_style), load_status])

        # Total Facility kW
        kw_avg = avg_data.get("pwr_total_facility_kw")
        kw_val = f"{kw_avg:.2f} kW" if kw_avg is not None else "N/A"
        kw_status = get_status_para(kw_avg is None or (kw_avg <= 20.0))
        trend_rows.append([Paragraph("Total Facility Load", body_style), Paragraph(kw_val, body_style), Paragraph("&lt; 20.0 kW", body_style), kw_status])

        # CPU Utilization
        cpu_avg = avg_data.get("it_cpu_utilization_pct")
        cpu_val = f"{cpu_avg:.1f} %" if cpu_avg is not None else "N/A"
        cpu_status = get_status_para(True)  # CPU util is dynamic
        trend_rows.append([Paragraph("IT Rack CPU Utilization", body_style), Paragraph(cpu_val, body_style), Paragraph("20.0 - 80.0 %", body_style), cpu_status])

        # Network Packet Loss
        loss_avg = avg_data.get("it_network_packet_loss_pct")
        loss_val = f"{loss_avg:.4f} %" if loss_avg is not None else "N/A"
        loss_status = get_status_para(loss_avg is None or (loss_avg <= 0.1))
        trend_rows.append([Paragraph("IT Network Packet Loss", body_style), Paragraph(loss_val, body_style), Paragraph("&lt; 0.1 %", body_style), loss_status])

        trend_table = Table(trend_rows, colWidths=[2.5 * inch, 1.8 * inch, 1.8 * inch, 1.4 * inch])
        trend_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), BORDER_COLOR),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOX', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(trend_table)
        story.append(Spacer(1, 10))

        # 4. Recent Alert Chronology Section
        story.append(Paragraph("2. Recent Incident Log & Chronology", h2_style))
        story.append(Paragraph(
            "Recent alert activity recorded in the datacenter event database:",
            body_style
        ))

        if not recent_events:
            story.append(Paragraph("• No recent incidents recorded for this scope.", body_style))
        else:
            evt_headers = [
                Paragraph("Timestamp (UTC)", bold_label_style),
                Paragraph("Alert ID", bold_label_style),
                Paragraph("Subsystem", bold_label_style),
                Paragraph("Severity", bold_label_style),
                Paragraph("Anomaly Type / Status", bold_label_style)
            ]
            evt_rows = [evt_headers]
            for e in recent_events:
                status_text = f"{e.get('anomaly_name')} ({e.get('event_type','onset').upper()})"
                evt_rows.append([
                    Paragraph(format_pdf_timestamp(e.get("timestamp_utc", "")), body_style),
                    Paragraph(e.get("anomaly_id", ""), body_style),
                    Paragraph(e.get("subsystem", ""), body_style),
                    Paragraph(str(e.get("severity", 1)), body_style),
                    Paragraph(status_text, body_style)
                ])

            evt_table = Table(evt_rows, colWidths=[1.8 * inch, 1.2 * inch, 1.1 * inch, 0.9 * inch, 2.5 * inch])
            evt_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), BORDER_COLOR),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('BOX', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(evt_table)

        # Footer branding signature
        story.append(Spacer(1, 25))
        branding_data = [[
            Paragraph("System health metrics gathered by OWL AI Engine.", ParagraphStyle('BrandS', parent=body_style, fontSize=7.5, textColor=colors.gray)),
            Paragraph("Security Level: RESTRICTED", ParagraphStyle('RefS', parent=body_style, alignment=TA_RIGHT, fontSize=7.5, textColor=colors.gray))
        ]]
        branding_table = Table(branding_data, colWidths=[3.75 * inch, 3.75 * inch])
        branding_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (0, 0), 'LEFT'),
            ('ALIGN', (1, 0), (1, 0), 'RIGHT'),
            ('LINEABOVE', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(branding_table)

        # Build
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        return pdf_bytes
