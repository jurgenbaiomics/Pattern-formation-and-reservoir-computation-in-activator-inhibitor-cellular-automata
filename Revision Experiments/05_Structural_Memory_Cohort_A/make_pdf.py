#!/usr/bin/env python3
"""Create a compact scientific note PDF from the frozen new-results package."""
from pathlib import Path
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT,TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,
                                Image,PageBreak,KeepTogether,HRFlowable)

HERE=Path(__file__).parent
OUT=HERE/'RESULTS_FULL'
PDF=HERE/'XMEM_R1_03_REVIEWER1_POINT2_REPORT.pdf'
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font_bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
if Path(font).exists():
    pdfmetrics.registerFont(TTFont('DejaVu',font))
    pdfmetrics.registerFont(TTFont('DejaVu-Bold',font_bold))
    FN='DejaVu';FNB='DejaVu-Bold'
else:
    FN='Helvetica';FNB='Helvetica-Bold'
INK=colors.HexColor('#182635')
BLUE=colors.HexColor('#1e4a6b')
GREY=colors.HexColor('#566373')
LIGHT=colors.HexColor('#edf2f6')
WHITE=colors.white

styles={
    'title':ParagraphStyle('title',fontName=FNB,fontSize=19.5,leading=24,textColor=INK,spaceAfter=6),
    'subtitle':ParagraphStyle('sub',fontName=FN,fontSize=9,leading=15,textColor=GREY,spaceAfter=10),
    'heading':ParagraphStyle('head',fontName=FNB,fontSize=11,leading=15,textColor=BLUE,spaceBefore=12,spaceAfter=5),
    'body':ParagraphStyle('body',fontName=FN,fontSize=8.8,leading=14,textColor=INK,spaceAfter=7),
    'small':ParagraphStyle('small',fontName=FN,fontSize=7.6,leading=12,textColor=INK,spaceAfter=5),
    'caption':ParagraphStyle('caption',fontName=FN,fontSize=7.5,leading=11,textColor=GREY,spaceAfter=9),
    'tablehead':ParagraphStyle('thead',fontName=FNB,fontSize=7.3,leading=11,textColor=WHITE),
    'table':ParagraphStyle('td',fontName=FN,fontSize=7.6,leading=11.5,textColor=INK),
}

def P(text,style='body'):
    return Paragraph(text,styles[style])

def table(rows,widths):
    dat=[]
    for i,row in enumerate(rows):
        dat.append([P(str(x),'tablehead' if i==0 else 'table') for x in row])
    t=Table(dat,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),BLUE),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[WHITE,LIGHT]),
        ('LINEBELOW',(0,-1),(-1,-1),.45,colors.HexColor('#ccd6df')),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),
        ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
    ]))
    return t

def img(name,w):
    im=Image(str(OUT/name))
    im.drawWidth=w
    from PIL import Image as PIL
    with PIL.open(OUT/name) as pic:
        im.drawHeight=w*pic.height/pic.width
    return im

corr=pd.read_csv(OUT/'correlation_results.csv',float_precision='round_trip')
scores=pd.read_csv(OUT/'configuration_results.csv',float_precision='round_trip')
primary=corr[(corr.outcome=='memory_accuracy') & (corr.metric.isin(('DNOS_p7','DPC_three_codec')))]

story=[]
story.append(P('Complexity–memory associations in a fresh activator–inhibitor CA experiment','title'))
story.append(P('XMEM–R1–03  |  Reviewer 1, Comment 2  |  New experimental evidence, not a historical figure reconstruction','subtitle'))
story.append(HRFlowable(width='100%',thickness=1.2,color=BLUE,spaceAfter=10))
story.append(P('<b>Research question.</b> Do the structural state-occupancy measures DNOS and DPC associate with held-out X-bit recall when both are calculated at <i>exactly the same</i> complete parameter configurations?','body'))
story.append(P('<b>Result.</b> Yes, positive configuration-level associations were observed in this newly specified experiment, especially for sigmoid. The strength and interpretation depend on whether geometry or the tuning variable is varied. No universal or causal relationship is implied.','body'))
story.append(P('Experimental design','heading'))
story.append(table([
    ['Design element','Fresh protocol'],
    ['Configuration grid','2 activation families × 6 tuning values × 8 spatial geometries = 96'],
    ['Autonomous complexity','24 independent final-state patterns per configuration (2,304 total)'],
    ['X-bit memory','32 five-bit sequences; 19 distractors; 5 projection seeds; balanced 4-fold held-out readout'],
    ['Code path','Original nested Moore-sum CA equations; corrected input overwrite; fixed seeded input projection'],
    ['Metrics','DNOS precision p=7 (source notebook); three-codec globally-normalised, 100-bin DPC'],
], [40*mm,135*mm]))
story.append(P('Primary configuration-matched associations','heading'))
rows=[['Family','Metric','Within-tuning ρ','95% cluster bootstrap CI','Exact profile p','Holm p (4)']]
for fam in ('sigmoid','step'):
    for metric in ('DNOS_p7','DPC_three_codec'):
        r=primary[(primary.family==fam)&(primary.metric==metric)].iloc[0]
        rows.append([fam,'DNOS' if metric=='DNOS_p7' else 'DPC',
                     f'{r.spearman_within_tuning:+.3f}',
                     f'[{r.within_tuning_cluster_boot_ci95_low:+.3f}, {r.within_tuning_cluster_boot_ci95_high:+.3f}]',
                     f'{r.p_exact_geometry_cluster_within_tuning:.4f}',
                     f'{r.primary_holm_p_four_tests:.4f}'])
story.append(table(rows,[26*mm,17*mm,26*mm,45*mm,30*mm,31*mm]))
story.append(Spacer(1,8))
story.append(P('Inference is at the full configuration level, not at the level of the 24 patterns or individual response bits. The main test permutes complete geometry profiles consistently across six tuning values (8! exact permutations) and applies Holm correction across four primary comparisons.','small'))
story.append(P('<b>Immediate-decoding control.</b> Mean accuracy is 0.918 (sigmoid) and 0.970 (logistic–step), versus 0.582 and 0.568 for delayed recall; balanced chance = 0.500. The difference distinguishes successful encoding from retention after distraction.','small'))

story.append(PageBreak())
story.append(P('Matched structural complexity versus held-out recall','title'))
story.append(P('Each observation is one complete configuration; colour denotes gain or relaxation. Some points overlap exactly.','subtitle'))
story.append(P('Panel A — DNOS (original precision p=7)','heading'))
story.append(img('scatter_dnos_p7.png',174*mm))
story.append(P('Panel B — three-codec DPC, computed over an independent calibration ensemble','heading'))
story.append(img('scatter_dpc_three_codec.png',174*mm))
story.append(P('Scatterplots display marginal, configuration-matched observations. The reported significance tests separately adjust for tuning and preserve repeated spatial geometry profiles.','caption'))

story.append(PageBreak())
story.append(P('Interpretation, audit and limits','title'))
story.append(P('What this establishes','heading'))
story.append(P('The methodological question posed by Reviewer 1 is feasible: DNOS and DPC can be paired with memory scores on complete parameter keys, provided the structural calibration ensembles are explicitly defined and DPC is not pseudoreplicated. This new dataset demonstrates positive relationships under such a protocol.'))
story.append(P('The important asymmetry','heading'))
story.append(P('For sigmoid, the within-geometry association across gain is also positive (ρ = +0.559 for DNOS; +0.540 for DPC). For logistic–step, the analogous associations are weak or negative (ρ = +0.024; −0.258), with exact tuning-profile permutation p values 0.943 and 0.371. The logistic–step DNOS geometry-cluster bootstrap interval also includes zero. Therefore the positive pooled results do not establish a monotonic response to changing λ.'))
story.append(P('Input identifiability and deviation from historical experiments','heading'))
story.append(P('The original X-bit C++ source uses an assignment in a conditional (`if (mode = 0)`) and reshuffles the spatial write projection at every token. Under fresh write masks, the original equal-weight codewords 0100 and 1000 are spatially exchangeable. The new experiment explicitly corrects overwrites and fixes the seeded input projection over episodes. This creates an interpretable task, but the results do not validate or reproduce Figures 6–7.'))
story.append(P('Observation protocol and definitions','heading'))
story.append(P('The autonomous final-state DNOS follows the original pattern notebook precision expression `unique(around(10^7 X, 7))`. The 100-bin DNOS is a separate sensitivity. DPC counts occupied compression-ratio bins over 24 autonomous patterns per complete configuration; gzip, lzma and zlib are separately normalised over a fixed family-wide pool. The raster encoding is a declared 8-bit RGB standardisation rather than the original PNG colormap pipeline.'))
story.append(P('Reproducibility','heading'))
story.append(P('All 96 configurations, 2,304 raw final states and 480 seeded readout arrays are included. The separate verification script recalculated every DNOS/compression score and every trained/readout result from the saved arrays, and re-derived the primary correlations without rerunning the CA. Verification status: <b>PASS</b>. Thirteen source/protocol unit tests pass.'))
story.append(P('Scope for the revised manuscript','heading'))
story.append(P('Report these results as an independent, fresh and exploratory matching experiment with explicitly corrected input encoding. Do not use them to retroactively certify the historical memory curves, claim a causal mechanism, infer a dynamical criticality threshold, or assert universal substrate-independent predictive power. Additional task and substrate checks are future work.'))
story.append(P('Data files: RESULTS_FULL/PROTOCOL.json, configuration_results.csv, correlation_results.csv, compression_per_pattern.csv, memory_per_seed.csv and paired raw NPZ files. Code: fresh_xmem.py and verify_results.py.','caption'))

def footer(c,doc):
    c.saveState()
    c.setFont(FN,8)
    c.setFillColor(GREY)
    c.line(18*mm,17*mm,192*mm,17*mm)
    c.drawString(19*mm,12*mm,'XMEM–R1–03 | Fresh matched complexity–memory experiment')
    c.drawRightString(191*mm,12*mm,f'{doc.page}')
    c.restoreState()

doc=SimpleDocTemplate(str(PDF),pagesize=A4,
    rightMargin=17*mm,leftMargin=18*mm,topMargin=17*mm,bottomMargin=22*mm)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(PDF)
