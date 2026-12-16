#!/usr/bin/env python3
"""Generate publication-facing concise XMEM-R1-04 audit PDF from the verified data."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER,TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Image,Spacer,PageBreak,KeepTogether
import pandas as pd

root=Path(__file__).resolve().parent
out=root/'RESULTS_CONFIRM'
pdf=root/'XMEM_R1_04_SCIENTIFIC_CONFIRMATION_REPORT.pdf'
old=pd.read_csv(root/'reference_R1_03'/'correlation_results.csv')
new=pd.read_csv(out/'correlation_results.csv')
joint=pd.read_csv(out/'R1_04_HIERARCHICAL_INTERVALS.csv')
sens=pd.read_csv(out/'R1_04_DPC_SENSITIVITY.csv')

navy=colors.HexColor('#172B42'); accent=colors.HexColor('#355F82'); light=colors.HexColor('#F2F5F7'); muted=colors.HexColor('#4F5C66')
ss=getSampleStyleSheet()
ss.add(ParagraphStyle(name='TitleCustom',parent=ss['Title'],fontName='Helvetica-Bold',fontSize=19,leading=23,textColor=navy,spaceAfter=10))
ss.add(ParagraphStyle(name='SubtitleCustom',parent=ss['Normal'],fontSize=10.5,leading=15,textColor=muted,spaceAfter=15))
ss.add(ParagraphStyle(name='SectionCustom',parent=ss['Heading2'],fontSize=12,leading=16,textColor=accent,spaceBefore=11,spaceAfter=8))
ss.add(ParagraphStyle(name='BodyCustom',parent=ss['Normal'],fontSize=9.5,leading=14,spaceAfter=9))
ss.add(ParagraphStyle(name='SmallCustom',parent=ss['Normal'],fontSize=8,leading=11,textColor=muted,spaceAfter=6))
ss.add(ParagraphStyle(name='TableHeaderCustom',parent=ss['Normal'],fontSize=8,leading=10,fontName='Helvetica-Bold',textColor=colors.white))
ss.add(ParagraphStyle(name='TableCellCustom',parent=ss['Normal'],fontSize=8.4,leading=12))

def para(s,sty='BodyCustom'):return Paragraph(s,ss[sty])

def make_table(rows,colwidths):
    cells=[]
    for i,row in enumerate(rows):
        cells.append([para(str(v),'TableHeaderCustom' if i==0 else 'TableCellCustom') for v in row])
    t=Table(cells,colWidths=colwidths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,light]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
        ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),
        ('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#D7DFE5'))]))
    return t


def footer(canvas,doc):
    canvas.saveState(); w,h=A4
    canvas.setStrokeColor(colors.HexColor('#D8E0E7'));canvas.line(19*mm,16.5*mm,w-19*mm,16.5*mm)
    canvas.setFont('Helvetica',8);canvas.setFillColor(muted)
    canvas.drawString(19*mm,12*mm,'XMEM-R1-04 | Frozen 96-configuration design | New independent random streams')
    canvas.drawRightString(w-19*mm,12*mm,str(doc.page))
    canvas.restoreState()

story=[]
story +=[para('Independent-seed confirmation of paired complexity and X-bit memory','TitleCustom'),
  para('XMEM-R1-04  |  Reviewer 1, Point 2  |  Verified experimental report','SubtitleCustom'),
  para('<b>Question.</b> Do configuration-matched associations between DNOS/DPC and held-out X-bit memory persist under newly seeded reservoir observations and input projections? This is a separate corrected-injection experiment, not a reproduction of historical Figures 6–7.'),
  para('Experimental freeze','SectionCustom'),
  para('The same <b>96 complete configurations</b> (2 activation families × 6 tuning values × 8 geometries), same update and task definitions, four disjoint evaluation folds and primary DNOS/DPC measures were retained. The frozen computational core SHA-256 is <font face="Courier" size="8">55e072328ab8c501...3d2543</font>. Only the autonomous and input-mask random streams changed.'),
  para('<b>New data:</b> 2,304 terminal patterns (24 newly seeded initial lattices per configuration, shared as paired initial conditions across configurations); 960 held-out memory evaluations (10 new projection seeds per configuration). No preexisting configuration or outcome was selected or dropped.'),
  para('Primary comparison: reference versus confirmation','SectionCustom')]
rows=[['Family','Measure','R1-03 rho','R1-04 rho (95% geom. CI)','Holm p']]
for f in ('sigmoid','step'):
    for met in ('DNOS_p7','DPC_three_codec'):
        a=old[(old.family==f)&(old.outcome=='memory_accuracy')&(old.metric==met)].iloc[0]
        z=new[(new.family==f)&(new.outcome=='memory_accuracy')&(new.metric==met)].iloc[0]
        rows.append([f,'DNOS' if met=='DNOS_p7' else 'DPC',f'{a.spearman_within_tuning:+.3f}',
                     f'{z.spearman_within_tuning:+.3f} [{z.within_tuning_cluster_boot_ci95_low:+.3f}, {z.within_tuning_cluster_boot_ci95_high:+.3f}]',
                     f'{z.primary_holm_p_four_tests:.4f}'])
story.append(make_table(rows,[77,61,83,173,66]))
story +=[Spacer(1,10),
   para('The statistic is Spearman correlation between structural complexity and delayed recall <b>after de-meaning within each tuning value</b>. The preferred p-value uses exact 8! permutations of whole geometry profiles across the six tunings, with Holm adjustment across four prespecified comparisons. The confidence limits resample the eight geometry profiles.'),
   para('<b>Result.</b> All four associations retained the same positive direction. The sigmoid effects have stronger support from geometry-cluster intervals; the logistic–step DNOS interval still includes zero. A significant conditional association is not evidence of causal complexity-driven memory improvement.'),
   para('Important limitations','SectionCustom'),
   para('The same 96 geometries/tuning design points and 32 five-bit sequences were reused. This is an independent-<i>random-stream</i> replication, not a fresh sample of geometries. DNOS and DPC are measured on independent autonomous terminal patterns, whereas memory is measured during input-driven trajectories. Neither metric is a formal dynamical order parameter or information-processing-capacity bound.')]
story.append(PageBreak())
story += [para('Replication and uncertainty','TitleCustom'),
    para('Figure 1. Primary within-tuning associations with 95% geometry-cluster bootstrap intervals. Paired geometry identities are retained across tuning values.','SmallCustom')]
img=Image(str(out/'R1_04_REPLICATION_WITH_CI.png'),width=175*mm,height=89*mm)
story.append(img)
story += [para('Within-geometry tuning is a different question','SectionCustom'),
    para('After controlling for geometry rather than for tuning, the sigmoid family retains positive correlations across gain, while the logistic–step family shows little evidence that changing relaxation within a fixed geometry systematically increases memory with complexity. This asymmetry replicated.' )]
rows=[['Family','Measure','Within-geometry rho','Exact 6! tuning-profile p']]
for f in ('sigmoid','step'):
    for met in ('DNOS_p7','DPC_three_codec'):
        z=new[(new.family==f)&(new.outcome=='memory_accuracy')&(new.metric==met)].iloc[0]
        rows.append([f,'DNOS' if met=='DNOS_p7' else 'DPC',f'{z.spearman_within_geometry:+.3f}',f'{z.p_exact_tuning_cluster_within_geometry:.4f}'])
story.append(make_table(rows,[90,86,132,152]))
story += [Spacer(1,10),para('Additional uncertainty','SectionCustom'),
   para('We separately resampled whole geometry profiles, the ten shared memory-projection seeds, and the 24 shared autonomous initial-state indices (1,200 bootstrap draws). DPC scaling bounds were held fixed within the new cohort. The resulting exploratory intervals were: sigmoid DNOS [+0.246, +0.940] and DPC [+0.413, +0.951]; logistic–step DNOS [−0.252, +0.762] and DPC [+0.074, +0.747]. They are conditional on the frozen finite geometry design and are not universal population intervals.'),
   para('Per-seed associations were calculated separately to diagnose dependence on random input projection. These are descriptive seed-distribution summaries, not 10 independent geometry-level statistical tests. See the included CSVs for all 40 values.')]
story.append(PageBreak())
story += [para('DPC measurement sensitivity','TitleCustom'),
   para('Figure 2. Descriptive correlations under changes in compressor, normalisation pool, binning, and raster encoding. These alternatives were specified in advance and did not replace the primary definition.','SmallCustom')]
story.append(Image(str(out/'R1_04_DPC_SENSITIVITY.png'),width=180*mm,height=98*mm))
story += [para('Stability across operational definitions','SectionCustom')]
for fam in ('sigmoid','step'):
    z=sens[sens.family==fam]
    story.append(para(f'<b>{fam.capitalize()}:</b> the within-tuning DPC association ranged from <b>{z.spearman_within_tuning.min():+.3f}</b> to <b>{z.spearman_within_tuning.max():+.3f}</b> across the prespecified measurement variants. All tested definitions retained a positive direction.'))
story += [para('Interpretation for Reviewer 1','SectionCustom'),
  para('The new study supplies actual configuration-matched evidence and independent-seed stability checks for the proposed relation between observable state-space organisation and memory. It supports a <b>conditional association</b>, strongest and more consistently replicated for the sigmoid family. It does <b>not</b> establish that more complexity universally causes greater computational power, or that the historic X-bit injector was correct.'),
  para('Reproducibility','SectionCustom'),
  para('The package includes the SHA-locked R1-03 simulation engine, R1-04 seed/design freeze, original C++ references, all raw state/readout arrays, complete config/seed/compression tables, exact-permutation statistics, 95% intervals, sensitivity variants, raw-data replay verifier, Jupyter notebook, and Windows PowerShell launcher. Unit tests: 13 frozen core plus 8 confirmation checks pass. All 2,304 pattern measurements and 960 readout evaluations were independently replayed from saved arrays.'),
  para('<b>Scientific boundary:</b> No further mechanistic/causal claims or unbiased MNIST performance claims are inferred from this study. Those require separately matched controls and validation.' ,'SmallCustom')]

doc=SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=19*mm,leftMargin=19*mm,
       topMargin=18*mm,bottomMargin=20*mm,title='XMEM-R1-04: independent-seed confirmation',
       author='Research verification package')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(pdf)
