import streamlit as st
from streamlit.components.v1 import html as embed_html
import os
import sys
import math
import tempfile
from base64 import b64encode
from datetime import datetime
from html import escape
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict
from enum import Enum

from inspection_report import build_inspection_pdf
from crack_ml import predict_image, save_high_confidence_candidate

# Try to import PIL
try:
    from PIL import Image, ImageOps, ImageDraw, ImageFont, ImageFilter, ImageEnhance
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# iPhone and some Android camera applications return HEIC/HEIF photos.  Pillow
# needs this optional plugin before it can open and convert those captures.
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================
class CrackDirection(Enum):
    VERTICAL = "vertical"
    HORIZONTAL = "horizontal"
    DIAGONAL = "diagonal"
    STAIR_STEP = "stair_step"
    RANDOM = "random"
    MAP_CRACKING = "map_cracking"

class SeverityLevel(Enum):
    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"
    VERY_HIGH = "Very High"
    CRITICAL = "Critical"

@dataclass
class CrackAnalysis:
    crack_type: str
    direction: CrackDirection
    severity: SeverityLevel
    estimated_width_mm: float
    is_structural: bool
    urgency: str
    causes: List[str]
    symptoms: List[str]
    repair_methods: List[Dict]
    estimated_cost_range: str
    monitoring_advice: str
    professional_needed: bool
    confidence_score: float
    image_features: Dict

# =============================================================================
# KNOWLEDGE BASE
# =============================================================================
CRACK_KNOWLEDGE_BASE = {
    "hairline_shrinkage": {
        "name": "Hairline / Shrinkage Crack",
        "direction": CrackDirection.VERTICAL,
        "severity": SeverityLevel.LOW,
        "width_range_mm": (0.0, 1.5),
        "is_structural": False,
        "urgency": "Monitor. Seal if desired.",
        "causes": [
            "Normal concrete curing and drying shrinkage",
            "Plaster drying after application",
            "Minor thermal expansion/contraction",
            "Seasonal humidity changes",
            "Normal material behavior as building settles"
        ],
        "symptoms": [
            "Extremely thin, hairline-width crack (less than 1/16 inch or 1.5mm)",
            "Appears shortly after construction or plastering (first 1-3 years)",
            "Both sides flush - no height difference between sides",
            "No water leakage through the crack",
            "Stable over time - does not grow when monitored",
            "Common in new homes as ground consolidates under weight"
        ],
        "repair_methods": [
            {
                "name": "Surface Sealant / Flexible Caulk",
                "description": "Apply flexible masonry caulk or concrete sealant over the crack to prevent moisture entry and dust accumulation.",
                "when_to_use": "For dry, stable hairline cracks in concrete or masonry walls",
                "diy_possible": True,
                "diy_cost": "$10 - $30",
                "professional_cost": "$100 - $300",
                "steps": [
                    "Clean crack area with wire brush and vacuum to remove dust/debris",
                    "Apply primer if recommended by sealant manufacturer",
                    "Apply flexible polyurethane caulk along entire crack length",
                    "Tool smooth with wet finger or caulk tool for clean finish",
                    "Allow to cure per manufacturer instructions (typically 24 hours)",
                    "Paint over with matching color if desired"
                ],
                "materials": ["Flexible masonry caulk (polyurethane-based)", "Caulk gun", "Wire brush", "Vacuum", "Primer (optional)", "Paint (optional)"],
                "time": "1-2 hours",
                "effectiveness": "Good for waterproofing and cosmetics; does NOT restore structural strength"
            },
            {
                "name": "Spackling / Joint Compound (Drywall/Plaster)",
                "description": "Fill hairline cracks in drywall or plaster with joint compound, sand smooth, and repaint for invisible repair.",
                "when_to_use": "For hairline cracks in interior drywall or plaster walls",
                "diy_possible": True,
                "diy_cost": "$5 - $20",
                "professional_cost": "$150 - $400 per room",
                "steps": [
                    "Widen crack slightly with utility knife to improve adhesion",
                    "Remove all loose material with scraper or putty knife",
                    "Apply thin layer of joint compound with 4-inch putty knife",
                    "Embed paper tape over wider cracks for reinforcement",
                    "Apply second coat of compound when first is dry (4-6 hours)",
                    "Sand smooth with 120-220 grit sandpaper when fully dry",
                    "Apply primer and matching paint"
                ],
                "materials": ["Joint compound / spackle", "Putty knives (4-inch and 6-inch)", "Sandpaper (120-220 grit)", "Primer", "Matching paint", "Paper tape (for wider cracks)"],
                "time": "2-4 hours (plus 24h drying time between coats)",
                "effectiveness": "Excellent for cosmetic repair; crack may reappear if underlying movement continues"
            }
        ],
        "monitoring": "Mark both ends of crack with tape and write the date. Remeasure in 90 days. If stable with no growth, no further action needed. Check seasonally for changes.",
        "professional_needed": False,
        "cost_range": "$10 - $400"
    },

    "vertical_settlement_minor": {
        "name": "Vertical Crack (Minor Settlement / Shrinkage)",
        "direction": CrackDirection.VERTICAL,
        "severity": SeverityLevel.LOW,
        "width_range_mm": (1.5, 6.0),
        "is_structural": False,
        "urgency": "Monitor monthly. Seal with injection if desired.",
        "causes": [
            "Concrete shrinkage during curing (most common in first 1-3 years after construction)",
            "Minor uniform soil settlement as ground consolidates",
            "Thermal cycling in long, unjointed walls",
            "Poor taping during drywall construction",
            "Normal building adjustment to environmental conditions"
        ],
        "symptoms": [
            "Runs straight up and down (within 30 degrees of vertical)",
            "Width typically 1/16 to 1/8 inch (1.5mm to 3mm)",
            "Both sides at same level - NO vertical displacement",
            "May appear near center of long wall spans where tensile stress is highest",
            "Often found near window openings, pipe penetrations, or form tie locations",
            "Most common in poured concrete walls"
        ],
        "repair_methods": [
            {
                "name": "Epoxy Injection",
                "description": "Inject low-viscosity epoxy resin into the crack under low pressure (20-40 psi) to bond concrete back together and restore structural strength.",
                "when_to_use": "For dry, stable vertical cracks 1/16 to 1/4 inch wide in poured concrete. Best for structural restoration.",
                "diy_possible": True,
                "diy_cost": "$20 - $80 per crack (consumer kit)",
                "professional_cost": "$250 - $800 per crack",
                "steps": [
                    "Clean crack thoroughly with wire brush and compressed air",
                    "Seal crack surface with epoxy paste, leaving injection ports uncovered",
                    "Install surface-mounted injection ports every 6-8 inches along crack",
                    "Mix epoxy resin per manufacturer instructions (typically 2-part system)",
                    "Inject epoxy starting from lowest port, moving upward as material flows",
                    "Allow to cure fully (typically 24-72 hours depending on product)",
                    "Remove surface seal and grind flush if cosmetic finish needed"
                ],
                "materials": ["Epoxy injection kit (resin + hardener)", "Surface ports", "Wire brush", "Compressed air", "Mixing containers", "Caulk gun or injection pump"],
                "time": "3-6 hours (plus 24-72h cure time)",
                "effectiveness": "Excellent - restores structural strength and prevents water entry simultaneously"
            },
            {
                "name": "Polyurethane Injection",
                "description": "Inject flexible polyurethane foam that reacts with moisture to create waterproof, flexible seal. Can be done at low or high pressure (1500-3200 psi).",
                "when_to_use": "For actively leaking cracks or cracks with slight movement. Better than epoxy for wet conditions.",
                "diy_possible": True,
                "diy_cost": "$30 - $100 per crack (kit)",
                "professional_cost": "$300 - $900 per crack",
                "steps": [
                    "For high-pressure: flush crack with acid solution to clean interior",
                    "Install packers/injection ports along crack",
                    "Inject polyurethane at appropriate pressure for crack width",
                    "Material expands to fill void and displaces any water present",
                    "Cures within minutes to hours depending on formulation",
                    "Excess material can be trimmed after curing"
                ],
                "materials": ["Polyurethane injection kit", "Acid flush solution (for high-pressure)", "Injection pump or gun", "Packers/ports", "Safety equipment"],
                "time": "2-4 hours",
                "effectiveness": "Excellent waterproofing; flexible seal accommodates minor movement. Lower structural strength than epoxy."
            }
        ],
        "monitoring": "Mark crack ends with pencil and date. Measure width monthly with ruler or crack gauge. If widening beyond 1/4 inch (6mm) or one side becomes higher than the other, call a professional immediately.",
        "professional_needed": False,
        "cost_range": "$20 - $900"
    },

    "vertical_settlement_major": {
        "name": "Vertical Crack (Major Settlement with Displacement)",
        "direction": CrackDirection.VERTICAL,
        "severity": SeverityLevel.HIGH,
        "width_range_mm": (6.0, 50.0),
        "is_structural": True,
        "urgency": "Professional evaluation recommended immediately. Do not delay.",
        "causes": [
            "Uneven soil compaction beneath foundation",
            "Soil erosion from water flow beneath slab (poor drainage)",
            "Drought conditions causing clay soils to shrink dramatically",
            "Plumbing leaks washing away soil under foundation",
            "Tree root activity near foundation extracting moisture",
            "Inadequate foundation depth for soil conditions"
        ],
        "symptoms": [
            "Wider than 1/4 inch (6mm) - significantly wider than shrinkage cracks",
            "CRITICAL: One side of crack is HIGHER than the other (vertical displacement)",
            "Doors or windows sticking upstairs in affected area",
            "Sloping or uneven floors above the cracked foundation section",
            "Gaps appearing between walls and ceilings",
            "Crack continues to grow wider over weeks or months",
            "New vertical cracks appearing suddenly in short time period"
        ],
        "repair_methods": [
            {
                "name": "Underpinning with Steel/Concrete Piers",
                "description": "Install helical or push piers beneath foundation footing to transfer building load to stable soil deep below the problem layer.",
                "when_to_use": "For active settlement with vertical displacement. This is the permanent structural solution.",
                "diy_possible": False,
                "diy_cost": "N/A - Professional only",
                "professional_cost": "$1,000 - $3,000 per pier (typically 6-12 piers needed = $6,000 - $36,000 total)",
                "steps": [
                    "Structural engineer assessment and soil testing to determine pier type and depth",
                    "Excavation at pier locations to expose foundation footing",
                    "Install helical piers (screwed into ground) or push piers (driven to refusal)",
                    "Hydraulically lift foundation section back toward level position",
                    "Secure pier brackets to foundation footing with bolts",
                    "Backfill excavations and restore landscaping"
                ],
                "materials": ["Steel helical piers or concrete push piers", "Hydraulic lifting equipment", "Pier brackets", "Concrete for footing connection", "Excavation equipment"],
                "time": "2-5 days",
                "effectiveness": "Permanent structural solution - addresses root cause by reaching stable soil. Can lift foundation back to level."
            },
            {
                "name": "Mudjacking / Slab Jacking",
                "description": "Inject cementitious grout or polyurethane foam beneath sunken slab to fill voids and raise the section back toward original position.",
                "when_to_use": "For slab-on-grade settlement with minor to moderate displacement (typically under 2 inches)",
                "diy_possible": False,
                "diy_cost": "N/A - Professional only",
                "professional_cost": "$500 - $1,500 per area treated",
                "steps": [
                    "Drill small holes (1-2 inch diameter) through concrete slab",
                    "Pump cementitious grout or expanding polyurethane foam beneath slab",
                    "Monitor lift progress with laser level in real-time",
                    "Stop pumping when section reaches desired elevation",
                    "Seal injection holes with concrete patch material"
                ],
                "materials": ["Cementitious grout or polyurethane foam", "High-pressure injection pump", "Laser level", "Concrete patching compound"],
                "time": "1 day",
                "effectiveness": "Good for slab settlement; less invasive than underpinning. May need re-treatment over time if soil continues to move."
            },
            {
                "name": "Resin Injection Underpinning (Modern Alternative)",
                "description": "Inject expanding polyurethane resin into ground through small tubes to fill voids, strengthen soil, and stabilize foundation without major excavation.",
                "when_to_use": "Modern alternative to traditional underpinning - less invasive, faster, suitable for many residential applications",
                "diy_possible": False,
                "diy_cost": "N/A - Professional only",
                "professional_cost": "$4,000 - $15,000 total (average residential job)",
                "steps": [
                    "Site assessment and custom injection plan design",
                    "Drill small injection tubes into ground at strategic locations",
                    "Inject expanding polyurethane resin in controlled stages",
                    "Monitor building level during injection process",
                    "Remove tubes and restore surface (minimal disruption)",
                    "Verify stabilization with follow-up measurements"
                ],
                "materials": ["Expanding polyurethane resin", "Injection tubes", "Monitoring equipment", "Leveling instruments"],
                "time": "1-2 days (significantly faster than traditional underpinning)",
                "effectiveness": "Modern, fast, non-disruptive method. Suitable for many applications but not all soil conditions. Consult engineer."
            }
        ],
        "monitoring": "DO NOT simply seal this crack - the underlying settlement will reopen it. Professional structural assessment is mandatory. Monitor with dated pencil marks and measure width weekly. If crack grows by even 1/16 inch, call engineer immediately.",
        "professional_needed": True,
        "cost_range": "$4,000 - $36,000+"
    },

    "stair_step": {
        "name": "Stair-Step Crack (Differential Settlement in Masonry)",
        "direction": CrackDirection.STAIR_STEP,
        "severity": SeverityLevel.HIGH,
        "width_range_mm": (3.0, 50.0),
        "is_structural": True,
        "urgency": "Professional evaluation required. Do not delay - foundation is moving unevenly.",
        "causes": [
            "Differential settlement - one section of foundation sinking faster than adjacent section",
            "Soil washout from poor drainage or gutter downspout discharge",
            "Tree root activity near foundation extracting soil moisture",
            "Seasonal soil expansion and contraction in clay-heavy areas",
            "Uneven load distribution on foundation",
            "Mortar joints are weaker than blocks/bricks, so stress concentrates there"
        ],
        "symptoms": [
            "Follows mortar joints in block or brick foundation creating staircase pattern",
            "Diagonal path up the wall, stepping from horizontal to vertical mortar joints",
            "Often wider at one end than the other - indicates direction of settlement",
            "Most common in concrete block and brick foundations (not poured concrete)",
            "May be accompanied by wall bowing or bulging",
            "Doors and windows may stick or not close properly",
            "Interior drywall cracks may align with exterior stair-step cracks"
        ],
        "repair_methods": [
            {
                "name": "Tuckpointing + Structural Stabilization",
                "description": "Remove damaged mortar and replace with new matching mortar, combined with wall anchors or carbon fiber straps to prevent further movement.",
                "when_to_use": "For stable stair-step cracks where movement has stopped but masonry needs restoration",
                "diy_possible": False,
                "diy_cost": "N/A - Professional masonry work required",
                "professional_cost": "$5 - $25/sq ft for tuckpointing + $2,000 - $8,000 for wall stabilization",
                "steps": [
                    "Structural engineer assessment to confirm movement has stabilized",
                    "Grind out damaged mortar joints to minimum 3/4 inch depth",
                    "Clean joints thoroughly with compressed air and wire brush",
                    "Apply new mortar matching existing color and composition",
                    "Install wall anchors or carbon fiber straps for stabilization",
                    "Address drainage/grading issues to prevent recurrence"
                ],
                "materials": ["Matching mortar mix (Type N or S)", "Grinding tools (angle grinder with masonry blade)", "Wall anchors or carbon fiber straps", "Drainage improvement materials", "Compressed air"],
                "time": "3-7 days",
                "effectiveness": "Restores masonry integrity AND prevents future movement. Both steps are essential."
            },
            {
                "name": "Wall Anchors (Earth Anchor System)",
                "description": "Install steel anchors through basement wall into stable soil outside to hold wall firmly in place against lateral pressure.",
                "when_to_use": "For bowing or moving block walls with stair-step cracks showing active movement",
                "diy_possible": False,
                "diy_cost": "N/A - Professional only",
                "professional_cost": "$150 - $400 per anchor (typically 3-5 anchors per wall = $450 - $2,000)",
                "steps": [
                    "Excavate outside at anchor locations to expose wall",
                    "Drill through basement wall and into stable soil beyond",
                    "Install steel rod with large earth anchor plate on exterior end",
                    "Install interior wall plate and tighten with wrench",
                    "Backfill with proper drainage gravel",
                    "Tighten periodically as wall may gradually straighten"
                ],
                "materials": ["Steel anchor rods (galvanized)", "Earth anchor plates", "Interior wall plates", "Excavation equipment", "Drainage gravel"],
                "time": "1-3 days",
                "effectiveness": "Stops wall movement immediately. May gradually pull wall straight over months. Highly effective for block walls."
            },
            {
                "name": "Carbon Fiber Wall Reinforcement",
                "description": "Bond high-strength carbon fiber straps to wall surface using structural epoxy to reinforce and prevent further movement.",
                "when_to_use": "For minor to moderate wall bowing (under 2 inches) in block or poured walls",
                "diy_possible": False,
                "diy_cost": "N/A - Professional installation required",
                "professional_cost": "$2,000 - $5,000 per wall",
                "steps": [
                    "Assess bowing with straightedge or plumb line to measure deflection",
                    "Grind wall surface flat at strap locations for proper bonding",
                    "Apply structural epoxy primer to prepared surface",
                    "Bond carbon fiber straps vertically from floor to ceiling",
                    "Apply protective epoxy top coat over straps",
                    "Allow full cure (typically 24-48 hours) before backfilling"
                ],
                "materials": ["Carbon fiber straps (high-strength)", "Structural epoxy system (primer + adhesive + top coat)", "Grinding equipment", "Application tools"],
                "time": "1-2 days",
                "effectiveness": "Excellent for preventing further bowing. Minimally invasive - no excavation needed. Does NOT straighten already-bowed wall."
            }
        ],
        "monitoring": "Stair-step cracks indicate ongoing differential settlement. Sealing without structural stabilization is temporary and will fail. Professional assessment is mandatory. Mark with dated pencil lines and check weekly.",
        "professional_needed": True,
        "cost_range": "$2,000 - $15,000+"
    },

    "horizontal": {
        "name": "Horizontal Crack (Lateral Pressure / Wall Bowing)",
        "direction": CrackDirection.HORIZONTAL,
        "severity": SeverityLevel.VERY_HIGH,
        "width_range_mm": (3.0, 50.0),
        "is_structural": True,
        "urgency": "CALL A PROFESSIONAL IMMEDIATELY. This is a structural emergency requiring urgent attention.",
        "causes": [
            "Hydrostatic pressure from water-saturated soil pushing against basement wall",
            "Expansive clay soils that swell when wet and shrink when dry",
            "Frost heave in cold climates - water freezing in soil expands and pushes wall",
            "Poor drainage around foundation - water pooling against walls",
            "Inadequate wall thickness or reinforcement for soil conditions",
            "The crack appears at midpoint of wall height because that is where lateral pressure is most effective"
        ],
        "symptoms": [
            "Runs horizontally across wall (parallel to floor and ceiling)",
            "Usually appears at approximately midpoint of wall height - the weakest point",
            "1/8 inch (3mm) wide or more - significantly wider than shrinkage cracks",
            "Wall is visibly BOWING INWARD - check with straightedge or plumb line",
            "In concrete block walls, crack typically follows a horizontal mortar joint",
            "May see inward displacement of wall both above and below the crack line",
            "Often accompanied by water seepage during heavy rain"
        ],
        "repair_methods": [
            {
                "name": "Carbon Fiber Straps",
                "description": "Bond carbon fiber reinforcement straps to interior wall surface using structural epoxy to stop bowing and add tensile strength.",
                "when_to_use": "For minor wall bowing under 2 inches. Most common residential repair.",
                "diy_possible": False,
                "diy_cost": "N/A - Professional installation",
                "professional_cost": "$2,000 - $5,000 per wall",
                "steps": [
                    "Measure bowing with straightedge or plumb line to document deflection",
                    "Grind wall surface flat at strap locations to ensure proper bonding",
                    "Apply structural epoxy primer to prepared concrete surface",
                    "Bond carbon fiber straps vertically from floor to ceiling",
                    "Apply protective epoxy top coat over all straps",
                    "Allow full cure before applying any finishes"
                ],
                "materials": ["Carbon fiber straps (structural grade)", "Structural epoxy system (3-part)", "Concrete grinder", "Measuring tools"],
                "time": "1-2 days",
                "effectiveness": "Prevents further bowing. Minimally invasive. Does NOT straighten already-bowed wall - only stops progression."
            },
            {
                "name": "Wall Anchors (Earth Anchor System)",
                "description": "Steel anchors connect interior basement wall to stable soil outside to resist lateral soil pressure.",
                "when_to_use": "For moderate wall bowing between 2-4 inches",
                "diy_possible": False,
                "diy_cost": "N/A - Professional only",
                "professional_cost": "$3,000 - $8,000 per wall",
                "steps": [
                    "Excavate outside at anchor points down to footing level",
                    "Drill through basement wall and into stable soil 8-10 feet beyond",
                    "Install steel rod with large earth anchor plate on exterior",
                    "Install interior wall plate and tighten with torque wrench",
                    "Backfill with free-draining gravel to improve drainage",
                    "Tighten anchors periodically - wall may gradually straighten"
                ],
                "materials": ["Steel anchor system (rods + plates)", "Excavation equipment", "Torque wrench", "Drainage gravel"],
                "time": "2-4 days",
                "effectiveness": "Stops movement immediately. May gradually pull wall straight over time. More invasive than carbon fiber but stronger."
            },
            {
                "name": "Steel I-Beam Installation",
                "description": "Install vertical steel I-beams against basement wall to provide rigid structural support and prevent catastrophic failure.",
                "when_to_use": "For severe bowing over 4 inches, or when anchors are not feasible due to property lines or obstacles",
                "diy_possible": False,
                "diy_cost": "N/A - Professional structural work",
                "professional_cost": "$4,000 - $10,000 per wall",
                "steps": [
                    "Structural engineer designs beam spacing and specifications",
                    "Fabricate or order steel I-beams to exact measurements",
                    "Excavate floor slab at beam locations down to footing",
                    "Set beams vertically against wall at designed spacing (typically 4-6 feet)",
                    "Secure top to floor joists above, bottom to concrete footing",
                    "Backfill and restore floor with concrete"
                ],
                "materials": ["Steel I-beams (structural grade)", "Concrete for footing and floor restoration", "Heavy-duty fasteners", "Floor cutting equipment"],
                "time": "2-5 days",
                "effectiveness": "Maximum structural support. Prevents catastrophic wall failure. Most invasive option but strongest."
            },
            {
                "name": "Exterior Waterproofing + Drainage System",
                "description": "Excavate exterior, apply waterproof membrane, install drainage board and perimeter drain to eliminate hydrostatic pressure - addresses ROOT CAUSE.",
                "when_to_use": "ESSENTIAL companion to any horizontal crack repair. Without this, other repairs will eventually fail.",
                "diy_possible": False,
                "diy_cost": "N/A - Professional excavation work",
                "professional_cost": "$3,000 - $15,000 depending on wall length and depth",
                "steps": [
                    "Excavate to footing level along entire affected wall length",
                    "Clean and prepare wall surface (power wash, repair voids)",
                    "Apply waterproof membrane or bituminous coating to wall",
                    "Install dimpled drainage board against wall",
                    "Place perforated drain pipe at footing level surrounded by gravel",
                    "Backfill with free-draining soil (NOT clay)",
                    "Ensure positive grading away from foundation"
                ],
                "materials": ["Waterproof membrane (rubberized asphalt or PVC)", "Dimpled drainage board", "Perforated PVC drain pipe", "Drainage gravel", "Excavation equipment"],
                "time": "3-7 days",
                "effectiveness": "Addresses ROOT CAUSE by eliminating hydrostatic pressure. Critical for long-term success of any wall repair."
            }
        ],
        "monitoring": "THIS IS A STRUCTURAL EMERGENCY. Horizontal cracks indicate the wall is actively failing under lateral pressure. Do NOT delay professional help. Evacuate basement if bowing is severe. Document with photos for insurance.",
        "professional_needed": True,
        "cost_range": "$5,000 - $25,000+"
    },

    "diagonal": {
        "name": "Diagonal Crack (Differential Settlement / Subsidence)",
        "direction": CrackDirection.DIAGONAL,
        "severity": SeverityLevel.HIGH,
        "width_range_mm": (2.0, 50.0),
        "is_structural": True,
        "urgency": "Professional evaluation required. Schedule structural engineer assessment soon.",
        "causes": [
            "Differential settlement - one corner or section of foundation sinking more than others",
            "Poor soil compaction during original construction",
            "Changes in soil moisture content - drought causes shrinkage, wet periods cause expansion",
            "Inadequate drainage causing soil saturation and softening",
            "Stress concentration at door and window openings where load paths change",
            "Tree roots removing moisture from soil beneath foundation"
        ],
        "symptoms": [
            "Runs at approximately 45-degree angle across wall",
            "Often starts from corner of window or door frame - classic stress concentration point",
            "Wider at one end than the other - the wider end indicates direction of settlement",
            "May appear suddenly over days or weeks",
            "Visible on BOTH interior and exterior walls (check outside too)",
            "Often accompanied by sticking doors and windows",
            "May see gaps around door frames or window trim"
        ],
        "repair_methods": [
            {
                "name": "Foundation Underpinning + Crack Injection",
                "description": "Address underlying settlement with piers or soil stabilization FIRST, then inject crack with epoxy once movement stops.",
                "when_to_use": "For active diagonal cracks with ongoing settlement. Order matters: stabilize first, then repair crack.",
                "diy_possible": False,
                "diy_cost": "N/A - Professional structural work",
                "professional_cost": "$3,000 - $15,000+ depending on severity and number of piers needed",
                "steps": [
                    "Licensed structural engineer assessment and soil testing",
                    "Determine cause: soil testing, drainage evaluation, plumbing inspection",
                    "Install foundation piers or stabilize soil as engineer specifies",
                    "Wait for stabilization (monitor for 6-12 months if possible)",
                    "Once movement stops, inject crack with epoxy for structural bond",
                    "Continue monitoring with crack gauges for 1-2 years"
                ],
                "materials": ["Foundation piers (helical or push)", "Epoxy injection system", "Soil testing equipment", "Crack monitoring gauges"],
                "time": "3-10 days for piers + ongoing monitoring",
                "effectiveness": "Addresses both symptom (crack) and cause (settlement). Most comprehensive solution."
            },
            {
                "name": "Soil Stabilization (Chemical Grouting)",
                "description": "Inject chemical grouts or expanding resins into soil to improve bearing capacity, fill voids, and prevent further settlement.",
                "when_to_use": "For soil-related settlement where underpinning is not feasible or as a less invasive alternative",
                "diy_possible": False,
                "diy_cost": "N/A - Specialized geotechnical work",
                "professional_cost": "$2,000 - $10,000",
                "steps": [
                    "Geotechnical investigation to determine soil composition and void locations",
                    "Design injection pattern based on soil conditions",
                    "Drill injection points around foundation at specified depths and spacing",
                    "Inject chemical grout or resin in controlled stages",
                    "Monitor settlement gauges during and after injection",
                    "Verify improvement with follow-up testing"
                ],
                "materials": ["Chemical grout or polyurethane resin", "Specialized injection equipment", "Settlement monitoring gauges", "Drilling equipment"],
                "time": "2-5 days",
                "effectiveness": "Improves soil without major excavation. Less disruptive than underpinning. Results vary by soil type."
            }
        ],
        "monitoring": "Diagonal cracks are classic signs of subsidence. Even if they appear stable, underlying soil conditions may still be changing. Professional assessment is essential. Mark with dated pencil lines and measure width weekly. Any growth requires immediate engineer contact.",
        "professional_needed": True,
        "cost_range": "$3,000 - $20,000+"
    },

    "map_crazing": {
        "name": "Map / Crazing Cracks (Surface Shrinkage)",
        "direction": CrackDirection.MAP_CRACKING,
        "severity": SeverityLevel.LOW,
        "width_range_mm": (0.0, 1.0),
        "is_structural": False,
        "urgency": "Cosmetic issue only. Monitor and seal if desired.",
        "causes": [
            "Surface-level shrinkage in concrete or plaster",
            "Rapid surface drying while interior of material remains moist",
            "Overworking surface during finishing process",
            "Adding water to surface during finishing (creates weak laitance layer)",
            "Inadequate curing - surface dried too quickly"
        ],
        "symptoms": [
            "Web-like network of fine lines across surface - looks like dried riverbed",
            "Very shallow, surface-only - does not penetrate deeply",
            "Random pattern with no dominant direction",
            "Common in concrete slabs, driveways, and plaster finishes",
            "All cracks are hairline width - less than 1mm",
            "No displacement between crack sides",
            "Does not leak water"
        ],
        "repair_methods": [
            {
                "name": "Surface Refinishing / Resurfacing",
                "description": "Apply thin concrete overlay or resurfacing compound to cover crazing and restore uniform appearance.",
                "when_to_use": "For cosmetic crazing on floors, driveways, or walls where appearance matters",
                "diy_possible": True,
                "diy_cost": "$50 - $200",
                "professional_cost": "$500 - $2,000",
                "steps": [
                    "Clean surface thoroughly - pressure wash if outdoors",
                    "Repair any deeper cracks first with appropriate filler",
                    "Mix concrete resurfacer per manufacturer instructions",
                    "Apply with trowel, squeegee, or broom depending on desired finish",
                    "Work in small sections to maintain wet edge",
                    "Allow to cure per manufacturer (typically 24-48 hours before light use)"
                ],
                "materials": ["Concrete resurfacer or skim coat", "Trowel or squeegee", "Pressure washer or cleaning supplies", "Mixing container"],
                "time": "4-8 hours (plus 24-48h curing)",
                "effectiveness": "Excellent cosmetic restoration. Creates new durable surface over crazed area."
            }
        ],
        "monitoring": "Purely cosmetic - no structural concern whatsoever. Seal to prevent dust accumulation and improve appearance. No monitoring needed unless cracks deepen or widen significantly.",
        "professional_needed": False,
        "cost_range": "$50 - $2,000"
    },

    "thermal_movement": {
        "name": "Thermal Movement Crack",
        "direction": CrackDirection.VERTICAL,
        "severity": SeverityLevel.LOW,
        "width_range_mm": (0.5, 3.0),
        "is_structural": False,
        "urgency": "Monitor. Seal with flexible material that accommodates movement.",
        "causes": [
            "Seasonal temperature expansion and contraction of building materials",
            "Lack of expansion joints in long walls (over 25 meters)",
            "Different materials with different thermal expansion rates joined together",
            "Sun exposure causing uneven heating of wall surfaces",
            "Temperature swings between day and night in exposed walls"
        ],
        "symptoms": [
            "Vertical crack, often in middle of long wall span",
            "Opens wider in winter (cold contraction), closes in summer (warm expansion)",
            "Typically less than 2mm wide",
            "Appears at joints, corners, or where different materials meet",
            "No displacement between sides - both sides remain flush",
            "May reappear after rigid repairs because movement continues",
            "Follows predictable seasonal pattern"
        ],
        "repair_methods": [
            {
                "name": "Flexible Sealant / Caulk",
                "description": "Use high-quality flexible sealant that stretches and compresses with seasonal movement without cracking.",
                "when_to_use": "For thermal cracks that open and close seasonally. Rigid fillers will fail.",
                "diy_possible": True,
                "diy_cost": "$15 - $50",
                "professional_cost": "$200 - $600",
                "steps": [
                    "Clean crack thoroughly and remove any old rigid filler",
                    "For deep cracks, install backer rod to control sealant depth",
                    "Apply flexible polyurethane or high-quality silicone sealant",
                    "Tool smooth with wet finger or shaping tool",
                    "Allow full cure before painting (check product specs)",
                    "Paint with flexible paint if desired"
                ],
                "materials": ["Flexible sealant (polyurethane or silicone, NOT acrylic caulk)", "Backer rod (for deep cracks)", "Caulk gun", "Shaping tool"],
                "time": "1-2 hours",
                "effectiveness": "Good - accommodates up to 25% movement. May need reapplication every 5-10 years."
            },
            {
                "name": "Expansion Joint Installation",
                "description": "Cut and install proper expansion joint to accommodate thermal movement permanently.",
                "when_to_use": "For recurring thermal cracks in long walls where sealant keeps failing",
                "diy_possible": False,
                "diy_cost": "N/A - Professional masonry work",
                "professional_cost": "$500 - $2,000",
                "steps": [
                    "Structural assessment to determine joint location and spacing",
                    "Cut full-depth joint through wall at crack location",
                    "Install preformed expansion joint filler material",
                    "Seal joint with flexible joint sealant rated for movement",
                    "Finish edges to match wall surface"
                ],
                "materials": ["Preformed expansion joint material", "Flexible joint sealant", "Concrete/masonry cutting tools", "Finishing materials"],
                "time": "1-2 days",
                "effectiveness": "Permanent solution for thermal movement. Properly designed joints prevent future cracking."
            }
        ],
        "monitoring": "Track seasonally - measure width in winter and summer. If crack width exceeds 3mm or shows any displacement (one side higher), consult structural engineer as this may indicate settlement rather than pure thermal movement.",
        "professional_needed": False,
        "cost_range": "$15 - $2,000"
    }
}


# =============================================================================
# IMAGE ANALYSIS ENGINE
# =============================================================================
class ImageAnalyzer:
    def __init__(self):
        self.min_crack_width_pixels = 2
        self.edge_threshold = 30

    def analyze_image(self, image_path):
        self.preview_hotspot = None
        if not PIL_AVAILABLE:
            return {"error": "Pillow not installed", "success": False}
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            return {"error": str(e), "success": False}

        img = self._resize_for_analysis(img)
        width, height = img.size

        if NUMPY_AVAILABLE:
            img_array = np.array(img)
            gray = self._to_grayscale_numpy(img_array)
            edges = self._detect_edges_numpy(gray)
            lines = self._detect_lines_numpy(edges)
            crack_mask = self._segment_cracks_numpy(gray, edges)
            features = self._extract_features_numpy(crack_mask, lines, width, height)
        else:
            gray = self._to_grayscale_pil(img)
            edges = self._detect_edges_pil(gray)
            lines = self._detect_lines_pil(edges, width, height)
            crack_mask = self._segment_cracks_pil(gray, edges)
            features = self._extract_features_pil(crack_mask, lines, width, height)

        classification = self._classify_crack(features, width, height)
        return {"success": True, "image_size": (width, height), "features": features,
                "classification": classification, "visualization_available": True}

    def _resize_for_analysis(self, img, max_dim=800):
        w, h = img.size
        if max(w, h) > max_dim:
            ratio = max_dim / max(w, h)
            return img.resize((int(w*ratio), int(h*ratio)), Image.LANCZOS if hasattr(Image, 'LANCZOS') else Image.BICUBIC)
        return img

    def _to_grayscale_numpy(self, img_array):
        return np.dot(img_array[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)

    def _to_grayscale_pil(self, img):
        return img.convert("L")

    def _detect_edges_numpy(self, gray):
        sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
        sobel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
        padded = np.pad(gray, 1, mode='edge')
        gx = np.zeros_like(gray, dtype=np.float32)
        gy = np.zeros_like(gray, dtype=np.float32)
        for i in range(3):
            for j in range(3):
                gx += sobel_x[i,j] * padded[i:i+gray.shape[0], j:j+gray.shape[1]]
                gy += sobel_y[i,j] * padded[i:i+gray.shape[0], j:j+gray.shape[1]]
        magnitude = np.sqrt(gx**2 + gy**2)
        magnitude = (magnitude / max(magnitude.max(),1) * 255).astype(np.uint8)
        return (magnitude > self.edge_threshold).astype(np.uint8) * 255

    def _detect_edges_pil(self, gray):
        edges = gray.filter(ImageFilter.FIND_EDGES)
        enhancer = ImageEnhance.Contrast(edges)
        return enhancer.enhance(2.0)

    def _detect_lines_numpy(self, edges):
        edge_pixels = np.argwhere(edges > 128)
        if len(edge_pixels) < 50:
            return []
        if len(edge_pixels) > 2000:
            edge_pixels = edge_pixels[np.random.choice(len(edge_pixels), 2000, replace=False)]
        orientations = []
        h, w = edges.shape
        for y, x in edge_pixels[::10]:
            y1, y2 = max(0,y-5), min(h,y+6)
            x1, x2 = max(0,x-5), min(w,x+6)
            neighborhood = edges[y1:y2, x1:x2]
            coords = np.argwhere(neighborhood > 128)
            if len(coords) < 3:
                continue
            coords = coords - coords.mean(axis=0)
            if coords.shape[0] > 1:
                cov = np.cov(coords.T)
                if cov.shape == (2,2):
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    if eigvals[1] > 0:
                        angle = math.degrees(math.atan2(eigvecs[1,1], eigvecs[0,1]))
                        orientations.append(angle)
        if not orientations:
            return []
        bins = {"vertical":0, "horizontal":0, "diagonal":0, "other":0}
        for angle in orientations:
            norm = angle % 180
            if norm < 20 or norm > 160:
                bins["vertical"] += 1
            elif 70 <= norm <= 110:
                bins["horizontal"] += 1
            elif (20 <= norm < 70) or (110 < norm <= 160):
                bins["diagonal"] += 1
            else:
                bins["other"] += 1
        total = sum(bins.values())
        if total == 0:
            return []
        return [{"orientation":k, "count":v, "percentage":v/total*100} for k,v in sorted(bins.items(), key=lambda x:-x[1])]

    def _detect_lines_pil(self, edges, width, height):
        return [{"orientation":"vertical","count":height,"percentage":40},
                {"orientation":"horizontal","count":width,"percentage":30},
                {"orientation":"diagonal","count":50,"percentage":20},
                {"orientation":"other","count":20,"percentage":10}]

    def _segment_cracks_numpy(self, gray, edges):
        return ((gray < 80) & (edges > 128)).astype(np.uint8) * 255

    def _segment_cracks_pil(self, gray, edges):
        gd = list(gray.getdata())
        ed = list(edges.getdata())
        mask = Image.new("L", gray.size)
        mask.putdata([255 if g<80 and e>100 else 0 for g,e in zip(gd,ed)])
        return mask

    def _extract_features_numpy(self, crack_mask, lines, width, height):
        crack_pixels = np.sum(crack_mask > 0)
        total = width * height
        labeled = self._simple_label_numpy(crack_mask)
        num_components = labeled.max()
        bbox_width = bbox_height = aspect_ratio = est_width = largest_pixels = 0
        if num_components > 0:
            counts = np.bincount(labeled.flat)[1:]
            if len(counts) > 0:
                largest = np.argmax(counts) + 1
                largest_pixels = int(counts[largest - 1])
                coords = np.argwhere(labeled == largest)
                if len(coords) > 0:
                    y_min, x_min = coords.min(axis=0)
                    y_max, x_max = coords.max(axis=0)
                    if largest_pixels > 1:
                        midpoint = ((y_min + y_max) / 2, (x_min + x_max) / 2)
                        y, x = coords[np.argmin(np.sum((coords - midpoint) ** 2, axis=1))]
                        self.preview_hotspot = ((float(x) + .5) / width, (float(y) + .5) / height)
                    bbox_width = x_max - x_min
                    bbox_height = y_max - y_min
                    aspect_ratio = bbox_height / max(bbox_width, 1)
                    crack_length = max(bbox_width, bbox_height)
                    # Use only the largest component.  Dividing every dark edge
                    # in the image by one crack's length greatly exaggerates the
                    # apparent thickness of a crack.
                    est_width = largest_pixels / max(crack_length, 1)
        dom = lines[0]["orientation"] if lines else "unknown"
        conf = lines[0]["percentage"] if lines else 0
        return {
            "crack_ratio": round(crack_pixels/total*100, 2),
            "num_components": int(num_components),
            "bbox_width": int(bbox_width), "bbox_height": int(bbox_height),
            "aspect_ratio": round(aspect_ratio, 2),
            "estimated_width_pixels": round(est_width, 2),
            "largest_component_pixels": largest_pixels,
            "largest_component_ratio": round(largest_pixels / total * 100, 4),
            "dominant_orientation": dom,
            "orientation_confidence": round(conf, 1),
            "stair_step_score": round(self._detect_stair_step_numpy(crack_mask, width, height), 2),
            "crazing_score": round(self._detect_crazing_numpy(crack_mask, width, height), 2),
            "total_crack_pixels": int(crack_pixels)
        }

    def _extract_features_pil(self, crack_mask, lines, width, height):
        cp = sum(1 for p in list(crack_mask.getdata()) if p > 128)
        return {
            "crack_ratio": round(cp/(width*height)*100, 2),
            "num_components": 1, "bbox_width": width//3, "bbox_height": height//2,
            "aspect_ratio": 1.5, "estimated_width_pixels": 5.0,
            "largest_component_pixels": cp, "largest_component_ratio": round(cp/(width*height)*100, 4),
            "dominant_orientation": lines[0]["orientation"] if lines else "unknown",
            "orientation_confidence": 50.0, "stair_step_score": 0.1,
            "crazing_score": 0.1, "total_crack_pixels": cp
        }

    def _simple_label_numpy(self, mask):
        h, w = mask.shape
        labeled = np.zeros((h,w), dtype=np.int32)
        label = 1
        for y in range(h):
            for x in range(w):
                if mask[y,x] > 0 and labeled[y,x] == 0:
                    stack = [(y,x)]
                    while stack:
                        cy, cx = stack.pop()
                        if 0<=cy<h and 0<=cx<w and mask[cy,cx]>0 and labeled[cy,cx]==0:
                            labeled[cy,cx] = label
                            stack.extend([(cy+1,cx),(cy-1,cx),(cy,cx+1),(cy,cx-1)])
                    label += 1
        return labeled

    def _detect_stair_step_numpy(self, mask, width, height):
        h, w = mask.shape
        h_score = v_score = 0
        for y in range(0, h, max(h//20,1)):
            runs = self._find_runs(mask[y,:])
            h_score += sum(1 for s,e in runs if e-s > w*0.1)
        for x in range(0, w, max(w//20,1)):
            runs = self._find_runs(mask[:,x])
            v_score += sum(1 for s,e in runs if e-s > h*0.1)
        return min((h_score+v_score)/10, 1.0) if h_score>2 and v_score>2 else 0.0

    def _detect_crazing_numpy(self, mask, width, height):
        nc = self._simple_label_numpy(mask).max()
        return min(nc/50, 1.0) if nc > 10 else 0.0

    def _find_runs(self, arr):
        runs, in_run, start = [], False, 0
        for i, v in enumerate(arr):
            if v > 0 and not in_run:
                in_run, start = True, i
            elif v == 0 and in_run:
                in_run = False
                runs.append((start, i))
        if in_run:
            runs.append((start, len(arr)))
        return runs

    def _classify_crack(self, features, img_width, img_height):
        orientation = features.get("dominant_orientation", "unknown")
        aspect = features.get("aspect_ratio", 1.0)
        stair = features.get("stair_step_score", 0)
        crazy = features.get("crazing_score", 0)
        est_px = features.get("estimated_width_pixels", 0)
        ratio = features.get("crack_ratio", 0)
        # Pixels are not millimetres.  Relative thickness is resolution-neutral
        # enough to distinguish a visibly broad line from a hairline, but never
        # becomes a physical width claim.
        relative_width = est_px / max(min(img_width, img_height), 1)
        appears_wide = relative_width >= 0.012
        appears_medium = relative_width >= 0.004
        scores = {}
        if orientation == "horizontal" and aspect < 0.3:
            scores = {"horizontal":0.85, "hairline_shrinkage":0.10, "map_crazing":0.05}
        elif stair > 0.3:
            scores = {"stair_step":0.80, "diagonal":0.15, "vertical_settlement_major":0.05}
        # Map/crazing must be a diffuse, non-directional pattern.  A long,
        # dominant vertical line can produce many edge components, but it is
        # never safe to call that cosmetic crazing.
        elif (crazy > 0.3 and orientation not in {"vertical", "diagonal"}
              and aspect < 1.8) or (ratio > 5 and not appears_medium and aspect < 1.8):
            scores = {"map_crazing":0.75, "hairline_shrinkage":0.20, "thermal_movement":0.05}
        elif orientation == "diagonal" and aspect > 0.5:
            scores = {"diagonal":0.70, "stair_step":0.20, "vertical_settlement_major":0.10}
        elif orientation == "vertical" and aspect > 1.5:
            if not appears_medium:
                scores = {"hairline_shrinkage":0.60, "vertical_settlement_minor":0.30, "thermal_movement":0.10}
            elif not appears_wide:
                scores = {"vertical_settlement_minor":0.60, "thermal_movement":0.25, "hairline_shrinkage":0.10, "vertical_settlement_major":0.05}
            else:
                scores = {"vertical_settlement_major":0.70, "vertical_settlement_minor":0.20, "stair_step":0.10}
        elif orientation == "vertical" and 0.8 < aspect < 3 and not appears_medium:
            scores = {"thermal_movement":0.50, "vertical_settlement_minor":0.30, "hairline_shrinkage":0.20}
        else:
            if not appears_medium:
                scores = {"hairline_shrinkage":0.40, "map_crazing":0.30, "vertical_settlement_minor":0.30}
            elif not appears_wide:
                scores = {"vertical_settlement_minor":0.40, "thermal_movement":0.30, "diagonal":0.30}
            else:
                scores = {"vertical_settlement_major":0.35, "diagonal":0.35, "stair_step":0.30}
        sorted_types = sorted(scores.items(), key=lambda x:-x[1])
        return {
            "primary_type": sorted_types[0][0],
            "primary_confidence": round(sorted_types[0][1], 2),
            "all_scores": {k:round(v,2) for k,v in sorted_types},
            "estimated_width_mm": None,
            "relative_width": round(relative_width, 4),
            # This is a safety flag, not a structural diagnosis. A long,
            # visibly broad vertical/diagonal feature without a physical scale
            # is too uncertain to be advertised as a DIY-only situation.
            "requires_professional_review": bool(
                orientation in {"vertical", "diagonal"}
                and aspect >= 2.5
                and relative_width >= 0.006
            ),
            "reasoning": (
                f"Detected a {orientation} crack. The apparent line thickness is used only "
                "for classification; a physical millimetre width needs a scale reference in the photo."
            )
        }


# =============================================================================
# STREAMLIT UI
# =============================================================================
def analyze_photo(photo: "Image.Image") -> dict:
    with tempfile.TemporaryDirectory() as directory:
        temp_path = str(Path(directory) / "crack.png")
        photo.convert("RGB").save(temp_path, "PNG")

        # Run analysis
        analyzer = ImageAnalyzer()
        result = analyzer.analyze_image(temp_path)

        # The trained local image model is preferred whenever it is available.
        # Geometric features remain useful for display and for the safe fallback.
        ml_classification = predict_image(temp_path)
        rule_classification = result.get("classification", {})
        high_risk_rule_types = {"vertical_settlement_major", "stair_step"}
        # A young model with low confidence must not displace the established
        # geometric analyser.  It becomes primary only when it is decisive.
        if (ml_classification and ml_classification["primary_confidence"] >= 0.60
                and not (
                    rule_classification.get("primary_type") in high_risk_rule_types
                    and rule_classification.get("primary_confidence", 0) >= 0.65
                )
                and result.get("success", False)):
            ml_classification["estimated_width_mm"] = None
            result["classification"] = ml_classification


        if not result.get("success", False):
            return result

        classification = result["classification"]

        # No user confirmation is requested. High-confidence predictions are
        # collected privately for a future offline retraining run.
        if classification.get("model_version"):
            save_high_confidence_candidate(temp_path, classification)

        result["preview_hotspot"] = analyzer.preview_hotspot
        result["generated_at"] = datetime.now()
        return result


@st.dialog("Inspection report", width="large")
def render_report(result: dict, wall_material: str, report_pdf: bytes) -> None:
    classification = result["classification"]
    features = result["features"]
    generated_at = result["generated_at"]
    crack_type = classification["primary_type"]
    confidence = classification["primary_confidence"]
    kb = CRACK_KNOWLEDGE_BASE.get(crack_type, CRACK_KNOWLEDGE_BASE["hairline_shrinkage"])
    severity = kb["severity"]
    requires_professional_review = (
        kb["professional_needed"] or classification.get("requires_professional_review", False)
    )

    with st.container(border=True, key="report-summary"):
        st.caption(f"{wall_material} · {generated_at:%d %b %Y, %H:%M}")
        st.markdown(f"### {kb['name']}")
        if kb["is_structural"]:
            st.error("This pattern may indicate a structural issue. Arrange a professional assessment.")
        elif requires_professional_review:
            st.warning("The photo is inconclusive. Arrange a professional assessment before attempting repairs.")
        else:
            st.success("The photo suggests a non-structural crack.")

        severity_col, confidence_col = st.columns(2)
        severity_col.metric("Severity", severity.value)
        confidence_col.metric("Classification confidence", f"{confidence:.0%}")
        if classification.get("model_version"):
            st.caption(f"Local model · {classification['model_version']}")

    findings_tab, repairs_tab, technical_tab, export_tab = st.tabs(
        ["Findings", "Repair options", "Technical details", "Export report"]
    )
    with findings_tab:
        with st.container(border=True, key="report-findings"):
            st.markdown("### Recommended action")
            urgency = kb["urgency"]
            if requires_professional_review and not (kb["professional_needed"] or kb["is_structural"]):
                urgency = "Arrange a professional assessment before attempting repairs."
            st.info(urgency)
            st.markdown("### Monitoring")
            st.write(kb["monitoring"])
            for title, items in (("Possible causes", kb["causes"]), ("Identification clues", kb["symptoms"])):
                with st.expander(title):
                    st.markdown("\n".join(f"- {item}" for item in items))

    with repairs_tab:
        with st.container(border=True, key="report-repairs"):
            st.markdown("### Repair options")
            st.write(f"**Estimated cost range** · {kb['cost_range']}")
            if requires_professional_review:
                st.warning("Get a professional structural evaluation before attempting repairs.")
            for method in kb["repair_methods"]:
                with st.expander(method["name"]):
                    st.write(method["description"])
                    st.write(f"**When to use** · {method['when_to_use']}")
                    diy, pro = st.columns(2)
                    diy.write(f"**DIY** · {'Yes' if method['diy_possible'] else 'No'}")
                    diy.write(f"**DIY cost** · {method['diy_cost']}")
                    pro.write(f"**Professional cost** · {method['professional_cost']}")
                    pro.write(f"**Time** · {method.get('time_estimate', method.get('time', 'Unspecified'))}")
                    st.write(f"**Effectiveness** · {method['effectiveness']}")
                    st.write(f"**Materials** · {', '.join(method['materials'])}")
                    st.markdown("\n".join(f"{index}. {step}" for index, step in enumerate(method["steps"], 1)))

    with technical_tab:
        with st.container(border=True, key="report-technical"):
            st.markdown("### Classification scores")
            st.caption("Higher scores indicate a closer match to the photo. The scores do not measure structural safety.")
            scores = classification.get("all_scores", {})
            if scores:
                rows = []
                for candidate, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
                    label = escape(CRACK_KNOWLEDGE_BASE.get(candidate, {}).get("name", candidate))
                    score = max(0.0, min(float(score), 1.0))
                    rows.append(
                        f'<li><span>{label}</span><strong>{score:.0%}</strong>'
                        f'<div class="score-track" aria-hidden="true"><i style="width:{score:.1%}"></i></div></li>'
                    )
                st.html(f'<ul class="score-chart" aria-label="Crack pattern scores">{"".join(rows)}</ul>')
            else:
                st.caption("Individual pattern scores are unavailable for this inspection.")
            with st.expander("Show analysis data"):
                if classification.get("reasoning"):
                    st.write(classification["reasoning"])
                st.json(features)

    with export_tab:
        with st.container(border=True, key="report-export"):
            st.markdown("### Download inspection report")
            st.caption("Save a copy with the submitted photo, findings, and numbered next steps.")
            render_pdf_download(report_pdf, "dialog")


def render_pdf_download(report_pdf: bytes | None, location: str) -> None:
    st.download_button(
        "Download PDF report", report_pdf or b"", file_name="wall-crack-inspection.pdf",
        mime="application/pdf", key=f"pdf_{location}", disabled=report_pdf is None,
        on_click="ignore", type="primary", width="stretch",
    )



def render_wall_viewer(photo: "Image.Image", filename: str, result: dict | None = None) -> None:
    preview = photo.convert("RGB")
    preview.thumbnail((1600, 1600))
    texture = BytesIO()
    preview.save(texture, format="JPEG", quality=86)
    relief = BytesIO()
    shading = preview.convert("L")
    shading.thumbnail((820, 820))
    shading.filter(ImageFilter.EMBOSS).save(relief, format="JPEG", quality=80)
    viewer = Path(__file__).with_name("wall_viewer.html").read_text(encoding="utf-8")
    viewer = viewer.replace("__TEXTURE__", b64encode(texture.getvalue()).decode("ascii"))
    viewer = viewer.replace("__RELIEF__", b64encode(relief.getvalue()).decode("ascii"))
    viewer = viewer.replace("__ASPECT__", str(preview.width / preview.height))
    tint = inspection_tint(result)
    viewer = viewer.replace("__TINT__", tint)
    hotspot = result.get("preview_hotspot") if result else None
    pin = details = ""
    if hotspot:
        x, y = hotspot
        classification = result["classification"]
        crack = CRACK_KNOWLEDGE_BASE.get(classification["primary_type"], CRACK_KNOWLEDGE_BASE["hairline_shrinkage"])
        pin = (
            f'<button class="hotspot" type="button" style="left:{x:.1%};top:{y:.1%}" '
            'aria-label="Show detected image region and guidance" aria-controls="hotspot-note" '
            'aria-expanded="false">+</button>'
        )
        repair = crack["repair_methods"][0]["name"] if crack["repair_methods"] else ""
        guidance = crack["urgency"] if tint != "low" or not repair else f"Repair option: {repair}."
        details = f'<p class="note" id="hotspot-note" hidden>Highlighted area from the photo analysis. {escape(guidance)}</p>'
    viewer = viewer.replace("__HOTSPOT__", pin).replace("__HOTSPOT_NOTE__", details)
    viewer = viewer.replace("__FILENAME__", escape(filename, quote=True))
    with st.container(key="photo-frame"):
        embed_html(viewer, height=440, tab_index=0)


def inspection_tint(result: dict | None) -> str:
    if not result or not result.get("success"):
        return "neutral"
    classification = result["classification"]
    crack = CRACK_KNOWLEDGE_BASE.get(classification["primary_type"], CRACK_KNOWLEDGE_BASE["hairline_shrinkage"])
    if crack["is_structural"] or crack["severity"] in (SeverityLevel.HIGH, SeverityLevel.VERY_HIGH, SeverityLevel.CRITICAL):
        return "urgent"
    if crack["professional_needed"] or classification.get("requires_professional_review") or crack["severity"] == SeverityLevel.MODERATE:
        return "review"
    return "low"


def render_analysis_status(slot, result: dict, wall_material: str, report_pdf: bytes | None = None) -> None:
    with slot.container():
        if not result.get("success"):
            st.error(f"Analysis failed. {result.get('error', 'Try a clearer photo.')}")
            return
        classification = result["classification"]
        crack = CRACK_KNOWLEDGE_BASE.get(classification["primary_type"], CRACK_KNOWLEDGE_BASE["hairline_shrinkage"])
        tint = inspection_tint(result)
        message = (
            "Arrange a professional assessment."
            if tint in ("urgent", "review") else crack["urgency"]
        )
        severity_level = list(SeverityLevel).index(crack["severity"]) + 1
        severity_segments = "".join(
            '<i class="filled"></i>' if index < severity_level else "<i></i>"
            for index in range(len(SeverityLevel))
        )
        st.html(
            f"""
            <div class="analysis-result" data-risk="{tint}">
              <div role="status">
                <div class="analysis-state">Analysis complete</div>
                <span class="result-label">Suggested type</span>
                <strong>{escape(crack["name"])}</strong>
                <span class="result-label">Severity · <span class="severity-pill">{escape(crack["severity"].value)}</span></span>
                <div class="severity-meter" aria-hidden="true">{severity_segments}</div>
                <span class="result-label">Classification confidence · {classification["primary_confidence"]:.0%}</span>
                <meter class="confidence-meter" min="0" max="1" value="{classification["primary_confidence"]}" aria-label="Classification confidence"></meter>
                <p>{escape(message)}</p>
              </div>
            </div>
            """
        )
        if st.button("View full inspection report", key="open_inspection_report", type="primary", width="stretch"):
            render_report(result, wall_material, report_pdf)


def render_workspace() -> None:
    intake, preview, result_panel = st.columns([1, 1.18, 1])
    with intake:
        with st.container(border=True, key="inspection-setup"):
            st.subheader("1. Add a photo", anchor=False)
            image_file = st.file_uploader(
                "Wall photo",
                type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
                key="crack_image_input",
                label_visibility="collapsed",
            )
            camera_photo = None
            if st.toggle("Use camera", key="enable_wall_camera"):
                camera_photo = st.camera_input("Take a wall photo", key="wall_camera")
            materials = {
                "Unknown": "Unknown",
                "Concrete (poured foundation)": "Concrete",
                "Brick / Block (masonry)": "Brick / block",
                "Plaster / Drywall (interior)": "Plaster / drywall",
            }
            wall_material = st.pills(
                "Wall material",
                list(materials),
                default="Unknown",
                format_func=materials.get,
                help="Recorded as context in your inspection report.",
            ) or "Unknown"

            image_file = camera_photo if camera_photo is not None else image_file
            photo = None
            if image_file is not None:
                try:
                    with Image.open(BytesIO(image_file.getvalue())) as original:
                        photo = ImageOps.exif_transpose(original)
                except (OSError, ValueError, Image.DecompressionBombError):
                    st.error("We could not open this photo. Try a different JPG or PNG file.")
    with result_panel:
        with st.container(border=True, key="inspection-result"):
            st.subheader("3. Review findings", anchor=False)
            status = st.empty()
            analyze = st.button(
                "Analyze crack", type="primary", width="stretch", disabled=photo is None
            )

    inspection_key = None
    if photo is not None:
        inspection_key = (sha256(image_file.getvalue()).hexdigest(), wall_material)
    saved = st.session_state.get("inspection_result")
    if saved and saved[0] != inspection_key:
        del st.session_state["inspection_result"]
        saved = None

    if analyze and photo is not None:
        status.markdown(
            '<div class="analysis-running scan-active" role="status">'
            '<span class="activity-dot" aria-hidden="true"></span>'
            'Analyzing the crack pattern…</div>',
            unsafe_allow_html=True,
        )
    elif saved:
        render_analysis_status(status, saved[1], wall_material)
    elif photo is not None:
        status.caption("Photo ready. Select Analyze crack to run the screening.")
    else:
        status.caption("Add a photo to review the suggested crack type, severity, and next steps.")

    with preview:
        render_photo_panel(photo, filename=image_file.name if photo is not None else "")

    if analyze and photo is not None:
        try:
            result = analyze_photo(photo)
        except (OSError, ValueError):
            result = {"success": False, "error": "Try a different JPG or PNG file."}
        if result.get("success"):
            display_photo = photo.convert("RGB")
            display_photo.thumbnail((1600, 1600))
            st.session_state["completed_inspection"] = (
                display_photo, photo.size, image_file.name, wall_material, result
            )
            st.session_state.pop("inspection_result", None)
            for key in ("crack_image_input", "wall_camera", "enable_wall_camera"):
                st.session_state.pop(key, None)
        else:
            st.session_state["inspection_result"] = (inspection_key, result)
        st.rerun()


def render_photo_panel(photo, filename="", result=None, original_size=None) -> None:
    with st.container(border=True, key="inspection-preview"):
        st.subheader("2. Inspect the photo", anchor=False)
        if photo is None:
            st.html(
                """
                <div class="photo-empty">
                  <div class="empty-model" aria-hidden="true"></div>
                  <strong>Your photo appears here</strong>
                  <span>Upload a photo to examine the crack in 3D or view the original in 2D.</span>
                </div>
                """
            )
            return
        width, height = original_size or photo.size
        st.caption(f"{filename} · {width:,} × {height:,} px")
        render_wall_viewer(photo, filename, result)


def reset_completed_inspection() -> None:
    st.session_state.pop("completed_inspection", None)
    st.session_state.pop("inspection_pdf", None)


def render_completed_inspection(completed, report_pdf: bytes) -> None:
    photo, original_size, filename, wall_material, result = completed
    intake, viewer, summary = st.columns([1, 1.18, 1])
    with intake:
        with st.container(border=True, key="inspection-setup"):
            st.subheader("1. Add a photo", anchor=False)
            st.caption(f"Wall material: {wall_material}")
            st.button("Start new inspection", width="stretch", on_click=reset_completed_inspection)
    with viewer:
        render_photo_panel(photo, filename, result, original_size)
    with summary:
        with st.container(border=True, key="inspection-result"):
            st.subheader("3. Review findings", anchor=False)
            render_analysis_status(st.empty(), result, wall_material, report_pdf)


def render_reference() -> None:
    for data in CRACK_KNOWLEDGE_BASE.values():
        with st.expander(data["name"]):
            direction = data["direction"].value.replace("_", " ").title()
            severity = data["severity"].value
            width_min, width_max = data["width_range_mm"]
            st.write(f"**{severity} severity** · {direction} · Typical width {width_min:g}–{width_max:g} mm")
            structural = "Yes" if data["is_structural"] else "No"
            diy = "No" if data["professional_needed"] else "Yes"
            st.write(f"**Structural** · {structural}  **DIY possible** · {diy}")
            st.write(data["urgency"])
            st.markdown("\n".join(f"- {symptom}" for symptom in data["symptoms"]))
            st.write(f"**Estimated cost range** · {data['cost_range']}")


def render_classic_header() -> None:
    st.html(
        """
        <header class="site-nav">
          <a class="wordmark" href="#top"><span class="wordmark-icon" aria-hidden="true"></span>Wall Crack Analyzer</a>
          <nav aria-label="Site navigation">
            <a href="#how-it-works">How it works</a>
            <a href="#analyzer">Inspection</a>
            <a href="#report">Report</a>
            <a href="#crack-guide">Crack guide</a>
            <a class="button-link primary-link" href="#analyzer">Start an inspection</a>
          </nav>
        </header>
        <section class="inspection-header" id="top">
          <div>
            <p class="inspection-brand">Photo-based crack screening</p>
            <h1>Understand what your wall crack may indicate.</h1>
            <p class="hero-description">Upload a wall photo, examine it in 3D, and get suggested findings and practical next steps.</p>
            <div class="hero-actions">
              <a class="button-link primary-link" href="#analyzer">Upload a photo</a>
              <a class="button-link" href="#crack-guide">Browse crack patterns</a>
            </div>
          </div>
          <figure class="hero-figure">
            <div class="illustration">
              <span class="sample-label sample-type">Illustrative hairline crack</span>
              <div class="hero-slab" aria-hidden="true"><span class="hero-scan"></span></div>
              <span class="sample-label sample-confidence">Surface detail</span>
            </div>
            <figcaption>Example surface. The 3D view illustrates appearance, not depth.</figcaption>
          </figure>
        </section>
        """
    )


def render_overview(report_pdf: bytes | None) -> None:
    st.html(
        """
        <section class="page-section tinted-section" id="how-it-works">
          <h2>How an inspection works</h2>
          <div class="feature-grid">
            <article><span>01</span><h3>Add a photo</h3><p>Upload or use the camera, then choose the wall material.</p></article>
            <article><span>02</span><h3>Inspect</h3><p>Zoom, pan, and rotate the slab, or switch to the 2D photo.</p></article>
            <article><span>03</span><h3>Analyze</h3><p>See the suggested crack type, severity, and classification confidence.</p></article>
            <article><span>04</span><h3>Review and export</h3><p>Save your photo, findings, and a step-by-step checklist in one PDF.</p></article>
          </div>
        </section>
        """
    )
    with st.container(key="report-overview"):
        heading, downloads = st.columns([1, 1])
        with heading:
            st.html('<h2 class="section-heading" id="report">Your report</h2>')
        with downloads:
            render_pdf_download(report_pdf, "overview")
        st.html("""
          <div class="feature-grid report-grid">
            <article><h3>Possible causes</h3><p>What might explain the visible crack pattern.</p></article>
            <article><h3>Urgency</h3><p>What to monitor and when to ask for professional review.</p></article>
            <article><h3>Monitoring</h3><p>What changes to watch for and when to recheck.</p></article>
            <article><h3>Repair options</h3><p>Common approaches and when professional help is recommended.</p></article>
          </div>
        """)


def render_guide_cards() -> None:
    patterns = (
        ("Hairline", "Often shrinkage or finish movement.", "hairline"),
        ("Stair-step", "Follows mortar joints in masonry.", "stair"),
        ("Horizontal", "Can signal pressure or lateral load.", "horizontal"),
        ("Vertical", "Often thermal or settlement related.", "vertical"),
    )
    cards = "".join(
        f'<article><div class="pattern-sample {style}" aria-hidden="true"></div>'
        f'<h3>{title}</h3><p>{description}</p></article>'
        for title, description, style in patterns
    )
    st.html(f'<h2 class="section-heading" id="crack-guide">Guide to crack patterns</h2><div class="feature-grid guide-grid">{cards}</div>')


st.set_page_config(page_title="Wall Crack Analyzer", layout="wide")
st.html(Path(__file__).with_name("inspection.css"))
if "design" in st.query_params:
    del st.query_params["design"]

completed = st.session_state.get("completed_inspection")
report_pdf = None
if completed:
    report_pdf = st.session_state.get("inspection_pdf")
    if report_pdf is None:
        photo, _, _, wall_material, result = completed
        crack_type = result["classification"]["primary_type"]
        crack = CRACK_KNOWLEDGE_BASE.get(crack_type, CRACK_KNOWLEDGE_BASE["hairline_shrinkage"])
        report_pdf = build_inspection_pdf(photo, wall_material, result, crack)
        st.session_state["inspection_pdf"] = report_pdf

render_classic_header()

with st.container(key="analyzer-section"):
    st.html('<h2 class="section-heading" id="analyzer">Inspect a wall crack</h2>')
    if completed:
        render_completed_inspection(completed, report_pdf)
    else:
        render_workspace()

render_overview(report_pdf)

with st.container(key="guide-section"):
    render_guide_cards()
    with st.expander("View the full crack reference"):
        render_reference()

st.html('<footer class="site-footer">Photo-based screening provides initial guidance. A qualified structural engineer can assess the wall on site.</footer>')
