"""Visual preview for six_point_derivation.tex when a TeX engine is unavailable."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'/'pdf'/'six_point_derivation-preview.pdf'
OUT.parent.mkdir(parents=True,exist_ok=True)
for name,file in [('Body','msyh.ttc'),('BodyBold','msyhbd.ttc')]:
    try: pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file,subfontIndex=0))
    except OSError: pass
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleX',parent=styles['Title'],fontName='BodyBold',fontSize=20,leading=24,textColor=colors.HexColor('#18324B'),alignment=TA_CENTER,spaceAfter=7))
styles.add(ParagraphStyle(name='SubX',parent=styles['Normal'],fontName='Body',fontSize=10.5,leading=14,textColor=colors.HexColor('#566D79'),alignment=TA_CENTER,spaceAfter=15))
styles.add(ParagraphStyle(name='H1X',parent=styles['Heading1'],fontName='BodyBold',fontSize=15,leading=19,textColor=colors.HexColor('#18324B'),spaceBefore=4,spaceAfter=7))
styles.add(ParagraphStyle(name='H2X',parent=styles['Heading2'],fontName='BodyBold',fontSize=11.5,leading=14,textColor=colors.HexColor('#087F7B'),spaceBefore=6,spaceAfter=5))
styles.add(ParagraphStyle(name='BodyX',parent=styles['BodyText'],fontName='Body',fontSize=9.1,leading=12.4,textColor=colors.HexColor('#243A49'),spaceAfter=6))
styles.add(ParagraphStyle(name='EqX',parent=styles['BodyText'],fontName='BodyBold',fontSize=9.6,leading=13,textColor=colors.HexColor('#18324B'),alignment=TA_CENTER,spaceBefore=3,spaceAfter=5))
styles.add(ParagraphStyle(name='SmallX',parent=styles['BodyText'],fontName='Body',fontSize=7.7,leading=10.3,textColor=colors.HexColor('#566D79'),spaceAfter=4))
styles.add(ParagraphStyle(name='CallX',parent=styles['BodyText'],fontName='Body',fontSize=8.7,leading=12,textColor=colors.HexColor('#243A49'),backColor=colors.HexColor('#E7F5F2'),borderColor=colors.HexColor('#A6D9D0'),borderWidth=.5,borderPadding=7,spaceBefore=4,spaceAfter=8))
def P(s,style='BodyX'): return Paragraph(s,styles[style])
def img(name,width=166*mm):
    path=ROOT/'paper_figures'/f'{name}.png'; w,h=PILImage.open(path).size
    return Image(str(path),width=width,height=width*h/w)
def footer(c,doc):
    c.saveState(); c.setStrokeColor(colors.HexColor('#D7E2E5')); c.setLineWidth(.5); c.line(25*mm,15*mm,A4[0]-25*mm,15*mm); c.setFont('Body',7); c.setFillColor(colors.HexColor('#566D79')); c.drawString(25*mm,9.5*mm,'Six-point derivation - visual preview'); c.drawRightString(A4[0]-25*mm,9.5*mm,str(doc.page)); c.restoreState()
story=[]
story += [P('From Three Observed Vertices to the Curved Past-Light-Cone Triangle','TitleX'),P('Plain-language derivation notes using p_i, t_i, b_i, v, and the same barycentric parameter','SubX'),P('<b>Setup.</b> The observer receives one photograph at time 0. The three observed vertex events are (p1,t1), (p2,t2), and (p3,t3). Their arrival time is the same, while their emission times are generally different. The same material vertices at observer time 0 are (b1,0), (b2,0), and (b3,0). For constant velocity v, p_i = b_i + v t_i.'),P('<b>Main idea.</b> The first triangle connects the three observed vertices with straight edges. The true past-light-cone image is curved. The second triangle is obtained by using a tangent estimate of emission time and moving the three reference vertices by their three estimated times. The exact curved surface lies between the two affine constructions.','CallX'),img('straight_triangle_derivation'),P('Figure 1. The reference triangle at time 0 and the three observed vertex events. The teal curves are the exact light-cone image, while the dark straight triangle is the first approximation.','SmallX'),PageBreak()]
story += [P('1. One material parameter','H1X'),P('Let lambda_i >= 0 and sum lambda_i = 1. The same lambda labels one fixed material point.'),P('b(lambda) = lambda_1 b_1 + lambda_2 b_2 + lambda_3 b_3','EqX'),P('At emission time t(lambda), this point is b(lambda) + v t(lambda). The past-light-cone condition is'),P('||b(lambda) + v t(lambda)|| = -t(lambda),   t(lambda) < 0.','EqX'),P('The exact observed event is (p(lambda),t(lambda)) with p(lambda) = b(lambda) + v t(lambda). As lambda varies, these events form a two-dimensional surface in four-dimensional space-time.'),P('2. The first straight-edge triangle','H1X'),P('The three known four-dimensional vertex events give the affine approximation'),P('(p_straight(lambda), t_straight(lambda)) = sum_i lambda_i (p_i,t_i).','EqX'),P('Its time component is t_straight(lambda) = sum_i lambda_i t_i. This uses the known vertex emission times and linearly interpolates them over the whole reference triangle. Its spatial component is the straight triangle that an ordinary rasterizer would fill. The interior is a proxy surface, not the exact curved image.','CallX')]
story += [P('3. The second safety triangle','H1X'),P('Choose the reference point b_c = (b_1+b_2+b_3)/3 and solve the light-cone equation there to obtain t_c. Build the tangent plane of emission time'),P('t_tangent(b) = t_c + grad(t)(b_c) dot (b-b_c).','EqX'),P('Evaluate this same plane at the three reference vertices. Let t_tangent_i be the three values and set p_tangent_i = b_i + v t_tangent_i. Connecting these three points gives the second spatial triangle. Every vertex can move by a different amount.','CallX'),img('support_triangle_derivation'),P('Figure 2. Along an edge, the straight interpolation is a lower emission-time bound, the true time curve lies above it, and the tangent plane gives an upper bound. In space, the gold triangle is the auxiliary safety triangle.','SmallX'),PageBreak()]
story += [P('4. Why the inequality is true','H1X'),P('Write the positive light-travel time as s(b) = -t(b). For uniform translation, s is convex because'),P('s(b) = [ sqrt((v dot b)^2 + (1-|v|^2)||b||^2) - v dot b ] / (1-|v|^2).','EqX'),P('The square-root term is a norm from a positive-definite quadratic form. Adding a linear term preserves convexity. Thus t=-s is concave.'),P('A concave function lies above its chord interpolation and below its tangent plane. Therefore, for every material lambda,'),P('t_straight(lambda) <= t_true(lambda) <= t_tangent(lambda).','EqX'),P('The word every is important. The guarantee applies to all edges and all interior points because it follows from the shape of the whole time function, not from checking only three samples.'),P('5. Six-point conservative hull','H1X'),P('For one lambda, the exact point is on the segment between the corresponding points in the two affine triangles. Hence it is a convex combination of the six spatial vertices p_1,p_2,p_3 and p_tangent_1,p_tangent_2,p_tangent_3. The six-point convex hull is therefore a candidate envelope. It can contain extra area. A fragment shader still evaluates the exact light-cone equation.'),P('This proof is for constant-velocity translation. Rotation and acceleration need separate bounds.','CallX')]
doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=25*mm,leftMargin=25*mm,topMargin=17*mm,bottomMargin=21*mm,title='Six-point derivation preview')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
