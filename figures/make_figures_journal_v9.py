#!/usr/bin/env python3
"""TinyRAG figures v9/v5 — dense journal style after JNCA reference study.
Layered dashed panels filled with drawn data shapes; evaluation matrix;
muted journal charts. Font >=9pt at 170mm, 600 DPI."""
import os, html
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_figures_clean_v8 import (Canvas, NAVY, INK, GREY, SALMON, SALMON_D,
    PINK, LAV, MINT, BLUE, PEACH, X, S)
OUT=os.path.dirname(os.path.abspath(__file__))
TEAL="#2E7D74"; BLUE_D="#4A7396"; GREEN_D="#3E7D52"; PURP="#7A6FB8"; OCHRE="#B07A2A"

def chip(c,x,y,w,text,fill,border,pt=9,bold=False):
    c.check(text,w-1.5,pt,bold)
    c.rrect(x,y,w,4.6,fill=fill,border=border,lw=0.35,r=2.3)
    c.text(x+w/2,y+2.3,text,pt=pt,bold=bold,color=NAVY,anchor="mm")
def doc_card(c,x,y,w,h,lines=4,fill="white",border=NAVY,lc="#9DB8CF",hl=None):
    c.rrect(x,y,w,h,fill=fill,border=border,lw=0.4,r=1.2)
    for i in range(lines):
        ly=y+3+i*((h-5)/max(1,lines-1)) if lines>1 else y+h/2
        if hl is not None and i==hl:
            c.d.rectangle([X(x+1.6),X(ly-1.5),X(x+w-1.6),X(ly+1.5)],fill="#F7DC8A")
        c.line(x+2,ly,x+w-2-(3 if i==lines-1 else 0),ly,color=lc,lw=0.55)
def vector_bars(c,cx,cy,w=20,h=11,color=TEAL):
    hs=[.5,.78,1,.66,.92,.58,.84,.72]; n=len(hs); bw=w/(n*1.8)
    for i,hh in enumerate(hs):
        x=cx-w/2+i*(w/n)
        c.rrect(x,cy+h/2-h*hh,bw,h*hh,fill=color,border=color,lw=0.15,r=bw/2)
def layer_stack(c,cx,cy,w=24,labels=("attn","FFN","attn","FFN"),fill="#DCE9F5",border=BLUE_D):
    for i,lab in enumerate(labels):
        y=cy-7+i*3.7
        c.rrect(cx-w/2,y,w,3.2,fill=fill,border=border,lw=0.35,r=0.8)
        c.text(cx,y+1.6,lab,pt=9,color=NAVY,anchor="mm")
def cylinder(c,cx,cy,w=16,h=13):
    x0,x1=cx-w/2,cx+w/2; yt,yb=cy-h/2,cy+h/2; eh=3.4
    c.d.rectangle([X(x0),X(yt+eh/2),X(x1),X(yb-eh/2)],fill="#EAF2FA")
    c.line(x0,yt+eh/2,x0,yb-eh/2,color=NAVY,lw=0.45); c.line(x1,yt+eh/2,x1,yb-eh/2,color=NAVY,lw=0.45)
    c.d.ellipse([X(x0),X(yb-eh),X(x1),X(yb)],fill="#EAF2FA",outline=NAVY,width=max(1,round(0.45*S)))
    c.d.ellipse([X(x0),X(yt),X(x1),X(yt+eh)],fill="white",outline=NAVY,width=max(1,round(0.45*S)))
    for r in range(2):
        for i in range(4):
            c.circle(cx-4.8+i*3.2,cy-1.2+r*3.4,0.8,fill=TEAL if (i+r)%2 else BLUE_D)

# ================= Figure 1 v9 =================
def figure1():
    c=Canvas(128)
    # ---- Band A
    c.dashed_rrect(1,1,168,53,"#FBF7F2","#C9BBA6")
    c.text(4,3,"(a)  Offline indexing — run once",pt=10,bold=True,color=NAVY,anchor="la")
    chip(c,138,2.6,28,"no network","#EAF4EA",GREEN_D,bold=True)
    panels=[("1 · Corpus",PINK),("2 · Chunking",LAV),("3 · Embedding",MINT),("4 · Local index",BLUE)]
    pw,gap,py,ph=39,4,9.5,43.5; centres=[]
    for i,(title,(fill,bd)) in enumerate(panels):
        x=1+i*(pw+gap); centres.append(x+pw/2)
        c.dashed_rrect(x,py,pw,ph,fill,bd)
        c.text(x+pw/2,py+1.8,title,pt=10,bold=True,color=NAVY)
        if i<3:
            c.block_arrow(x+pw+gap/2,py+20,w=3.8,h=3.4)
    # corpus content
    x=1
    doc_card(c,x+4,py+14,15,19,lines=5)
    doc_card(c,x+6.5,py+11.5,15,19,lines=5,fill="#FDF6EC",border=OCHRE,lc="#D9B078")
    chip(c,x+22,py+12,15.5,"SQuAD","white",PINK[1])
    chip(c,x+22,py+17.6,15.5,"Wikipedia","white",PINK[1])
    chip(c,x+22,py+23.2,15.5,"seed 42","white",PINK[1])
    c.text(x+pw/2,py+34.5,"447 passages",pt=9.5,bold=True,color=NAVY)
    c.text(x+pw/2,py+38.8,"500 questions",pt=9)
    # chunking content
    x=1+pw+gap
    doc_card(c,x+4.5,py+10,30,10,lines=3,border=PURP,lc="#B9B0DE")
    for sx in (x+14.5,x+24.5):
        c.line(sx,py+10,sx,py+20,color=SALMON_D,lw=0.6)
    c.d.rectangle([X(x+13),X(py+10.6),X(x+16),X(py+19.4)],fill="#F5C6B8")
    c.d.rectangle([X(x+23),X(py+10.6),X(x+26),X(py+19.4)],fill="#F5C6B8")
    c.text(x+pw/2,py+21.2,"overlap 128",pt=9,italic=True,color=SALMON_D)
    for j in range(3):
        doc_card(c,x+3.5+j*11.3,py+25.5,10,7,lines=2,fill=["#E4F2E7","#FDF0DC","white"][j],
                 border=[GREEN_D,OCHRE,PURP][j],lc="#B9CFC0")
    c.text(x+pw/2,py+34.5,"1,024 characters",pt=9.5,bold=True,color=NAVY)
    c.text(x+pw/2,py+38.8,"529 chunks",pt=9)
    # embedding content
    x=1+2*(pw+gap)
    for j,t in enumerate(["tok","tok","tok"]):
        chip(c,x+5+j*10,py+9.8,9,t,"white",MINT[1])
    c.down_arrow(x+pw/2,py+16.4,w=2.6,h=2.6,color=TEAL)
    layer_stack(c,x+pw/2,py+21.8,w=25)
    vector_bars(c,x+pw/2,py+30.6,w=24,h=5)
    c.text(x+pw/2,py+34.5,"all-MiniLM-L6-v2",pt=9.5,bold=True,color=NAVY)
    c.text(x+pw/2,py+38.8,"384-d · trunc. 256 wp",pt=9)
    # index content
    x=1+3*(pw+gap)
    cylinder(c,x+11,py+17,w=16,h=14)
    # matrix grid
    gx,gy=x+22,py+10.5
    shades=["#BFD9EE","#7FB3D5","#D6EAF8","#4A7396","#A9CCE3","#2E5F7A"]
    for r in range(4):
        for col in range(4):
            c.rect(gx+col*3.6,gy+r*3.6,3.2,3.2,fill=shades[(r*4+col)%6],border="white",lw=0.2)
    c.text(gx+7,gy+14.9,"529 × 384",pt=9,bold=True,color=NAVY)
    chip(c,x+4,py+29.0,31,"exact search","white",BLUE[1])
    c.text(x+pw/2,py+34.5,"stored on the laptop",pt=9.5,bold=True,color=NAVY)
    c.text(x+pw/2,py+38.8,"index ≈ 0.8 MB",pt=9)
    # ---- gutter connector index -> retrieve (3rd online panel)
    opw,ogap=26,2.4; retrieve_cx=1+2*(opw+ogap)+opw/2
    c.line(centres[3],54,centres[3],57.5,color=BLUE_D,lw=0.55,dashed=True)
    c.line(centres[3],57.5,retrieve_cx,57.5,color=BLUE_D,lw=0.55,dashed=True)
    lab="search the index"; lw_=c.textw(lab,9,italic=True)
    c.d.rectangle([X(105-lw_/2-2),X(55),X(105+lw_/2+2),X(60)],fill="white")
    c.text(105,57.5,lab,pt=9,italic=True,color=BLUE_D,anchor="mm")
    c.down_arrow(retrieve_cx,59.8,w=3.4,h=3.8,color=BLUE_D)
    # ---- Band B
    oy=62
    c.dashed_rrect(1,oy,168,52,"#FDF6EC",PEACH[1])
    c.text(4,oy+2,"(b)  Online answering — per question, CPU only",pt=10,bold=True,color=NAVY,anchor="la")
    chip(c,132,oy+1.6,34,"top-1 chunk only","#FBEAEA",SALMON_D,bold=True)
    titles=["5 · Question","6 · Embed","7 · Retrieve","8 · Prompt","9 · Generate","10 · Answer"]
    fills=[PEACH,MINT,MINT,BLUE,LAV,PINK]
    for i,(title,(fill,bd)) in enumerate(zip(titles,fills)):
        x=1+i*(opw+ogap)
        c.dashed_rrect(x,oy+8.5,opw,41.5,fill,bd)
        c.check(title,opw-2,9.5,True); c.text(x+opw/2,oy+10.2,title,pt=9.5,bold=True,color=NAVY)
        if i<5: c.block_arrow(x+opw+ogap/2,oy+27,w=2.2,h=3)
    def ox(i): return 1+i*(opw+ogap)
    # question
    x=ox(0); doc_card(c,x+3,oy+16,20,13,lines=3,border=OCHRE,lc="#D9B078",hl=1)
    c.text(x+opw/2,oy+31,"“In what year…?”",pt=9,italic=True,color=NAVY)
    c.text(x+opw/2,oy+35.6,"500 questions",pt=9.5,bold=True,color=NAVY)
    c.text(x+opw/2,oy+39.6,"seed 42",pt=9)
    c.text(x+opw/2,oy+43.4,"SQuAD dev",pt=9)
    # embed
    x=ox(1); vector_bars(c,x+opw/2,oy+21,w=19,h=11)
    chip(c,x+3.5,oy+28.5,19,"384-d","white",MINT[1],bold=True)
    c.text(x+opw/2,oy+35.6,"MiniLM",pt=9.5,bold=True,color=NAVY)
    c.text(x+opw/2,oy+39.6,"same model",pt=9)
    c.text(x+opw/2,oy+43.4,"as indexing",pt=9)
    # retrieve ranked list
    x=ox(2)
    for r in range(5):
        y=oy+15.5+r*3.9
        top=(r==0)
        c.rrect(x+2.5,y,21,3.4,fill="#F7DC8A" if top else "white",
                border=SALMON_D if top else "#C4CEDA",lw=0.45 if top else 0.3,r=0.8)
        c.text(x+4,y+1.7,f"#{r+1}",pt=9,bold=top,color=SALMON_D if top else GREY,anchor="lm")
        c.line(x+9.5,y+1.7,x+21.5,y+1.7,color="#8A6D1F" if top else "#C4CEDA",lw=0.55)
    c.text(x+opw/2,oy+35.6,"top-1 only",pt=9.5,bold=True,color=NAVY)
    c.text(x+opw/2,oy+39.6,"over 529 chunks",pt=9)
    c.text(x+opw/2,oy+43.4,"Recall@1 80.2%",pt=9)
    # prompt card
    x=ox(3)
    secs=[("Instruction","#DCE9F5",BLUE_D),("Chunk (top-1)","#D8F0DC",GREEN_D),("Question","#FDEBD0",OCHRE)]
    for j,(lab,fill,bd) in enumerate(secs):
        y=oy+15.5+j*6.4
        c.rrect(x+2,y,22,5.6,fill=fill,border=bd,lw=0.4,r=1)
        c.check(lab,21,9,True); c.text(x+opw/2,y+1.2,lab,pt=9,bold=True,color=NAVY)
    c.text(x+opw/2,oy+35.6,"shortest phrase",pt=9,bold=True,color=NAVY)
    c.text(x+opw/2,oy+39.6,"instruction",pt=9)
    c.text(x+opw/2,oy+43.4,"chat template",pt=9)
    # generate
    x=ox(4); layer_stack(c,x+opw/2,oy+21.5,w=20,labels=("attn","FFN","attn","FFN"),
                          fill="#ECE9F7",border=PURP)
    chip(c,x+1.2,oy+29,23.6,"greedy ≤32 tok","white",LAV[1])
    c.text(x+opw/2,oy+35.6,"SmolLM2-1.7B",pt=9.5,bold=True,color=NAVY)
    c.text(x+opw/2,oy+39.6,"Instruct",pt=9)
    c.text(x+opw/2,oy+43.4,"FP32 ≈ 6.8 GB",pt=9)
    # answer
    x=ox(5)
    c.rrect(x+3,oy+16,20,9,fill="white",border=GREEN_D,lw=0.5,r=2)
    c.text(x+opw/2,oy+20.5,"1969",pt=12,bold=True,color=GREEN_D,anchor="mm")
    c.d.polygon([(X(x+7),X(oy+24.8)),(X(x+10),X(oy+24.8)),(X(x+6.4),X(oy+27.6))],fill="white",outline=GREEN_D)
    chip(c,x+2,oy+29,22,"EM 37.2%","#EAF4EA",GREEN_D,bold=True)
    c.text(x+opw/2,oy+35.6,"shortest phrase",pt=9,bold=True,color=NAVY)
    c.text(x+opw/2,oy+39.6,"Token F1 0.5179",pt=9)
    c.text(x+opw/2,oy+43.4,"10.98 s/question",pt=9)
    # ---- hardware strip
    hy=116
    c.rrect(1,hy,168,10.5,fill="#EEF3F8",border="#84A9C9",lw=0.45,r=2)
    # laptop glyph
    c.rrect(5,hy+2,11,7,fill="white",border=NAVY,lw=0.45,r=0.8)
    c.line(4,hy+9.4,17,hy+9.4,color=NAVY,lw=0.7)
    c.text(10.5,hy+5.5,"CPU",pt=9,bold=True,color=NAVY,anchor="mm")
    c.text(20,hy+5.25,"Intel Core i7-10610U · 16 GB RAM · 4 threads",pt=9.5,bold=True,color=NAVY,anchor="lm")
    chip(c,96,hy+3,30,"no GPU","white",SALMON_D,bold=True)
    chip(c,128,hy+3,17,"no server","white",SALMON_D,bold=True)
    chip(c,147,hy+3,20,"no API","white",SALMON_D,bold=True)
    return c.save("Figure1_TinyRAG_Architecture_v9.png")

# ================= Figure 2 v5: evaluation matrix =================
def figure2():
    c=Canvas(121)
    # protocol strip
    c.rrect(1,1,168,13,fill=BLUE[0],border=BLUE[1],lw=0.45,r=2)
    c.text(4,2.6,"Shared protocol — same 500 SQuAD questions (seed 42), one component changes at a time",
           pt=9.5,bold=True,color=NAVY,anchor="la")
    items=["447 passages","1,024-char chunks","top-1 (default)","greedy decoding","≤32 tokens","EM / Token F1"]
    widths=[24,30,23,29,20,24]; x=4
    for t,w in zip(items,widths):
        chip(c,x,7.6,w,t,"white",BLUE[1]); x+=w+2.2
    # matrix header
    cols=[(4,32,"Condition"),(36,36,"Context / retriever"),(72,28,"Reader"),
          (100,26,"Hardware"),(126,43,"What it isolates")]
    hy=16
    c.rrect(1,hy,168,7,fill=NAVY,border=NAVY,lw=0.4,r=1)
    for x,w,lab in cols:
        c.text(x+2,hy+3.5,lab,pt=9.5,bold=True,color="white",anchor="lm")
    rows=[
      ("REF",BLUE,"1","No-RAG","none (removed)","SmolLM2-1.7B","CPU orig. + T4","model knowledge unaided"),
      ("REF",BLUE,"2","TinyRAG","dense top-1 chunk","SmolLM2-1.7B","CPU orig. + T4","value of evidence"),
      ("DIAG",MINT,"3","Gold","whole gold passage","SmolLM2-1.7B","T4 GPU rerun","retrieval ceiling"),
      ("DIAG",MINT,"4","Random","seeded non-gold","SmolLM2-1.7B","T4 GPU rerun","relevant vs any text"),
      ("SWAP",LAV,"5","BM25","sparse lexical top-1","SmolLM2-1.7B","T4 GPU rerun","lexical vs dense"),
      ("SWAP",LAV,"6","Extractive","dense top-1 chunk","extractive span*","T4 + CPU prof.","generation vs extraction"),
      ("SWAP",LAV,"7","Quantised","dense top-1 chunk","SmolLM2 Q4","VM CPU only","precision vs cost"),
    ]
    ry=23.8; rh=9.6
    for i,(grp,(fill,bd),num,cond,ctx,reader,hw,iso) in enumerate(rows):
        y=ry+i*rh
        c.rrect(1,y,168,rh-0.8,fill=fill,border=bd,lw=0.4,r=1)
        c.rrect(1,y,3.2,rh-0.8,fill=bd,border=bd,lw=0.3,r=1)
        c.circle(8,y+(rh-0.8)/2,2.7,fill=NAVY)
        c.text(8,y+(rh-0.8)/2,num,pt=9,bold=True,color="white",anchor="mm")
        vals=[cond,ctx,reader,hw,iso]
        for (x,w,_),v in zip(cols,vals):
            bold=(x==4)
            c.check(v,w-3 if x>4 else w-8,9.5 if bold else 9,bold)
            c.text(x+(8 if x==4 else 2),y+(rh-0.8)/2,v,pt=9.5 if bold else 9,bold=bold,
                   color=NAVY if bold else INK,anchor="lm")
    # group legend
    ly=ry+7*rh+1.5
    for j,(lab,(fill,bd)) in enumerate([("Reference points",BLUE),("Diagnostic controls",MINT),("Component swaps",LAV)]):
        x=4+j*38
        c.rrect(x,ly,5,4.2,fill=fill,border=bd,lw=0.4,r=0.8)
        c.text(x+6.5,ly+2.1,lab,pt=9,color=NAVY,anchor="lm")
    c.text(167,ly+2.1,"* span reader trained on SQuAD v2",pt=9,italic=True,color=OCHRE,anchor="rm")
    # hardware separation strip
    hy2=ly+7
    c.rrect(1,hy2,168,16.5,fill=PEACH[0],border=PEACH[1],lw=0.45,r=2)
    c.text(4,hy2+2,"Hardware separation — never mixed",pt=9.5,bold=True,color=NAVY,anchor="la")
    c.text(167,hy2+2,"GPU = answer quality only",pt=9,italic=True,color=OCHRE,anchor="ra")
    cols3=[("#3E8853","Original run · CPU","i7-10610U, 16 GB — headline"),
           ("#C97A2B","Diagnostic rerun · T4 GPU","EM / F1 only, labelled"),
           ("#4A7396","Profiling · CPU only","VM CPU; i7 extractive (§6.8)")]
    for i,(dot,head,sub) in enumerate(cols3):
        x=4+i*56
        c.circle(x+1.8,hy2+8.6,1.8,fill=dot)
        c.check(head,50,9.5,True); c.text(x+5.4,hy2+7.2,head,pt=9.5,bold=True,color=NAVY,anchor="la")
        c.check(sub,47,9); c.text(x+5.4,hy2+11.4,sub,pt=9,anchor="la")
    return c.save("Figure2_Evaluation_Design_v5.png")

# ================= Charts v5: muted journal style =================
plt.rcParams.update({"font.family":"Liberation Sans","font.size":9,
  "axes.edgecolor":"#5A6B7A","axes.linewidth":0.8,"xtick.color":INK,"ytick.color":INK,
  "text.color":INK,"axes.labelcolor":INK})
def style_ax(ax,ylabel=None,ylim=None):
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    ax.tick_params(direction="in",length=3.5,labelsize=9)
    ax.yaxis.grid(True,color="#E3E9F0",lw=0.7); ax.set_axisbelow(True)
    if ylabel: ax.set_ylabel(ylabel,fontsize=9.5)
    if ylim: ax.set_ylim(*ylim)
def panel(ax,letter):
    ax.set_title(f"({letter})",fontsize=10.5,fontweight="bold",color=INK,loc="left",pad=5)
def save_fig(fig,name,footnote):
    fig.text(0.012,0.012,footnote,fontsize=9,color=GREY,va="bottom",ha="left")
    p=os.path.join(OUT,name); fig.savefig(p,dpi=600,facecolor="white"); plt.close(fig)
    from PIL import Image as I; print(name,I.open(p).size); return p

def figure3():
    groups=["512\n1,005 chunks","768\n651 chunks","1,024*\n529 chunks","BM25†\n529 chunks"]
    r1=[72.8,76.4,80.2,84.2]; r5=[93.6,94.0,95.2,95.6]; r10=[95.2,97.0,97.2,97.4]
    mrr=[0.819,0.846,0.870,0.896]  # untruncated, paper Table 3 (not MRR@10)
    fig,axes=plt.subplots(1,2,figsize=(170/25.4,92/25.4),gridspec_kw={"width_ratios":[2.3,1],"wspace":0.24})
    fig.subplots_adjust(left=0.07,right=0.985,top=0.84,bottom=0.25)
    ax=axes[0]; x=np.arange(4); w=0.25
    series=[(r1,"Recall@1","#4C78A8"),(r5,"Recall@5","#54A24B"),(r10,"Recall@10","#E5A33C")]
    for k,(vals,lab,col) in enumerate(series):
        bars=ax.bar(x+(k-1)*w,vals,w,label=lab,color=col,edgecolor="white",lw=0.7)
        for i,(b,v) in enumerate(zip(bars,vals)):
            if i==3: b.set_hatch("///"); b.set_edgecolor("#5A6B7A")
            if i==2: b.set_edgecolor("#B23A2E"); b.set_linewidth(1.6)
            ax.text(b.get_x()+b.get_width()/2-(0.07 if (i==3 and k==0) else 0),v+(3.4 if k==2 else 1.4),f"{v:.1f}",ha="center",va="bottom",fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(groups,fontsize=9)
    style_ax(ax,"Recall (%)",(0,112)); panel(ax,"a"); ax.set_xlabel("Chunk size (characters)",fontsize=9.5)
    ax.legend(ncol=3,fontsize=9,frameon=True,facecolor="white",edgecolor="#C4CEDA",
              loc="upper left",bbox_to_anchor=(-0.01,1.27),handlelength=1.6,columnspacing=1.2)
    ax=axes[1]
    bars=ax.bar(x,mrr,0.56,color=["#B9B0DE","#B9B0DE","#B9B0DE","#CFC8E8"],edgecolor="white",lw=0.7)
    bars[3].set_hatch("///"); bars[3].set_edgecolor("#6A5FA8")
    bars[2].set_edgecolor("#B23A2E"); bars[2].set_linewidth(1.6)
    for b,v in zip(bars,mrr):
        ax.text(b.get_x()+b.get_width()/2,v+0.02,f"{v:.3f}",ha="center",va="bottom",fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["512","768","1,024*","BM25†"],fontsize=9)
    style_ax(ax,"MRR (untruncated)",(0,1.05)); panel(ax,"b"); ax.set_xlabel("Chunk size (characters)",fontsize=9.5)
    return save_fig(fig,"Figure3_Retrieval_Results_v5.png",
      "* chosen configuration (red outline); generator received the top-1 chunk only.  † BM25 audit at\n"
      "1,024-character chunks (hatched), same sample.  Point estimates; 95% CIs in Table 3 (n = 500, seed 42).")

def figure4():
    fig,axes=plt.subplots(2,2,figsize=(170/25.4,104/25.4))
    fig.subplots_adjust(left=0.08,right=0.985,top=0.93,bottom=0.17,hspace=0.95,wspace=0.30)
    def two(ax,letter,vals,ylabel,ylim,fmt,note):
        bars=ax.bar([0,1],vals,0.5,color=["#4C78A8","#E8836B"],edgecolor="white",lw=0.8)
        for b,v in zip(bars,vals):
            ax.text(b.get_x()+b.get_width()/2,v+ylim[1]*0.02,fmt.format(v),ha="center",va="bottom",fontsize=9.5)
        yb=ylim[1]*0.88
        ax.plot([0,0,1,1],[yb-ylim[1]*0.035,yb,yb,yb-ylim[1]*0.035],color="#5A6B7A",lw=1.1)
        ax.text(0.5,yb+ylim[1]*0.025,note,ha="center",va="bottom",fontsize=9)
        ax.set_xticks([0,1]); ax.set_xticklabels(["No-RAG","TinyRAG"],fontsize=9.5)
        style_ax(ax,ylabel,ylim); panel(ax,letter)
    two(axes[0,0],"a",[5.4,37.2],"Exact Match (%)",(0,54),"{:.1f}%","+31.8 pts (95% CI 27.6–36.0)")
    two(axes[0,1],"b",[0.1205,0.5179],"Token F1",(0,0.70),"{:.4f}","×4.3")
    two(axes[1,0],"c",[7.55,10.98],"Generation time (s/question)",(0,16),"{:.2f} s","mean +3.43 s per question")
    ax=axes[1,1]
    bars=ax.bar([0,1],[80.2,37.2],0.5,color=["#54A24B","#E8836B"],edgecolor="white",lw=0.8)
    for b,v in zip(bars,[80.2,37.2]):
        ax.text(b.get_x()+b.get_width()/2,v+2.2,f"{v:.1f}%",ha="center",va="bottom",fontsize=9.5)
    ax.annotate("",xy=(1.38,80.2),xytext=(1.38,37.2),
                arrowprops=dict(arrowstyle="<->",color="#5A6B7A",lw=1.2))
    ax.text(1.38,84,"43.0-pt gap",ha="center",va="bottom",fontsize=9)
    ax.set_xlim(-0.6,1.8)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Recall@1\n(evidence supplied)","Exact Match\n(answer)"],fontsize=9.5)
    style_ax(ax,"% of 500 questions",(0,115)); panel(ax,"d")
    return save_fig(fig,"Figure4_EndToEnd_Results_v5.png",
      "Original CPU run (Intel i7-10610U, 16 GB RAM); panel (d) compares Recall@1, the evidence actually supplied,\n"
      "with Exact Match (Recall@5 = 95.2% was unused headroom).  McNemar 163 vs 4, p < 0.0001 (n = 500, seed 42).")

def figure5():
    xs=[447,2067,10000,20958]
    data={"Hybrid (BM25 + MiniLM)":("#B23A2E","o",[87.8,75.2,72.2,70.6],[97.4,94.0,90.8,87.8]),
          "BM25":("#6A5FA8","s",[84.2,76.4,73.2,70.0],[95.6,93.2,89.4,88.4]),
          "MiniLM (dense)":("#2E7D74","^",[80.2,64.2,57.8,55.6],[95.2,87.0,84.4,81.4])}
    off={0:{"Hybrid (BM25 + MiniLM)":[(10,8),(0,-15),(0,-15),(-6,8)],
            "BM25":[(22,6),(0,8),(0,8),(-6,-15)],
            "MiniLM (dense)":[(12,-22),(0,-15),(0,-15),(-6,-15)]},
         1:{"Hybrid (BM25 + MiniLM)":[(10,8),(0,8),(0,8),(-6,-15)],
            "BM25":[(28,-14),(0,-15),(0,-15),(-6,8)],
            "MiniLM (dense)":[(0,-18),(0,-15),(0,-15),(-6,-15)]}}
    fig,axes=plt.subplots(1,2,figsize=(170/25.4,88/25.4))
    fig.subplots_adjust(left=0.07,right=0.985,top=0.84,bottom=0.23,wspace=0.18)
    for pi,ax in enumerate(axes):
        for name,(col,mk,r1,r5) in data.items():
            vals=r1 if pi==0 else r5
            ax.plot(xs,vals,color=col,marker=mk,ms=6,mfc="white",mew=1.6,lw=1.9,label=name)
            for xv,v,(dx,dy) in zip(xs,vals,off[pi][name]):
                ax.annotate(f"{v:.1f}",(xv,v),textcoords="offset points",xytext=(dx,dy),
                            ha="center",fontsize=9)
        ax.set_xscale("log"); ax.set_xlim(350,26500); ax.set_xticks(xs)
        ax.set_xticklabels(["447","2,067","10,000","20,958"],fontsize=9)
        ax.set_xlabel("Corpus size (passages, log scale)",fontsize=9.5)
        style_ax(ax,"Recall@1 (%)" if pi==0 else "Recall@5 (%)",(47,95) if pi==0 else (77,101))
        panel(ax,"a" if pi==0 else "b")
    axes[0].legend(ncol=3,fontsize=9,frameon=True,facecolor="white",edgecolor="#C4CEDA",
                   loc="upper left",bbox_to_anchor=(-0.01,1.29),handlelength=1.8,columnspacing=1.2)
    return save_fig(fig,"Figure5_Corpus_Scaling_v5.png",
      "Dense exact search on local CPU; same 500 seed-42 questions, 1,024-character chunks; y-axes truncated.\n"
      "Distractors are SQuAD train/dev contexts; 20,958 passages = every unique SQuAD context.")

# ================= drawio sources (editable, same geometry) =================
class D:
    def __init__(self,h_mm):
        self.cells=[]; self.i=2; self.h=h_mm*10
    def _id(self): self.i+=1; return str(self.i)
    def box(self,x,y,w,h,value="",fill="none",stroke="none",fs=90,bold=False,dashed=False,align="center",color=INK,italic=False,shape="rounded"):
        style=(f"{'rounded=1' if shape=='rounded' else 'rounded=0'};whiteSpace=wrap;html=1;"
               f"fillColor={fill};strokeColor={stroke};fontSize={fs};fontFamily=Helvetica;"
               f"fontStyle={1 if bold else 2 if italic else 0};fontColor={color};align={align};verticalAlign=middle;"
               +("dashed=1;dashPattern=8 5;" if dashed else ""))
        if shape=="ellipse": style="ellipse;whiteSpace=wrap;html=1;"+style.split(";",2)[2]
        if shape=="cylinder": style="shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;size=15;"+style.split(";",2)[2]
        cid=self._id()
        self.cells.append(f'<mxCell id="{cid}" value="{html.escape(value)}" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x*10:.0f}" y="{y*10:.0f}" width="{w*10:.0f}" height="{h*10:.0f}" as="geometry"/></mxCell>')
        return cid
    def text(self,x,y,w,value,fs=90,bold=False,align="center",color=INK,italic=False,h=5):
        return self.box(x,y,w,h,value,fs=fs,bold=bold,align=align,color=color,italic=italic)
    def arrow(self,x1,y1,x2,y2,color=SALMON,width=6,dashed=False):
        cid=self._id()
        style=(f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor={color};strokeWidth={width};"
               f"endArrow=block;endFill=1;"+("dashed=1;dashPattern=8 5;" if dashed else ""))
        self.cells.append(f'<mxCell id="{cid}" style="{style}" edge="1" parent="1">'
                          f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x1*10:.0f}" y="{y1*10:.0f}" as="sourcePoint"/>'
                          f'<mxPoint x="{x2*10:.0f}" y="{y2*10:.0f}" as="targetPoint"/></mxGeometry></mxCell>')
    def save(self,name):
        xml=('<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="app.diagrams.net"><diagram name="Page-1">'
             f'<mxGraphModel dx="1700" dy="{self.h:.0f}" grid="1" gridSize="10" page="1" pageScale="1" '
             f'pageWidth="1700" pageHeight="{self.h:.0f}"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
             +"\n".join(self.cells)+'</root></mxGraphModel></diagram></mxfile>')
        p=os.path.join(OUT,name); open(p,"w").write(xml); print(name,len(self.cells),"cells")

def drawio1():
    d=D(128)
    d.box(1,1,168,53,"",fill="#FBF7F2",stroke="#C9BBA6",dashed=True)
    d.text(4,2.5,90,"(a)  Offline indexing — run once",fs=100,bold=True,color=NAVY,align="left")
    panels=[("1 · Corpus",PINK,"447 passages · 500 questions\nSQuAD · Wikipedia · seed 42"),
            ("2 · Chunking",LAV,"1,024 characters · overlap 128\n529 chunks"),
            ("3 · Embedding",MINT,"all-MiniLM-L6-v2\n384-d · trunc. 256 wp"),
            ("4 · Local index",BLUE,"529 × 384 · exact search\nstored on the laptop · ≈0.8 MB")]
    pw,gap,py,ph=39,4,9.5,43.5
    for i,(t,(fill,bd),det) in enumerate(panels):
        x=1+i*(pw+gap)
        d.box(x,py,pw,ph,"",fill=fill,stroke=bd,dashed=True)
        d.text(x,py+1,pw,t,fs=100,bold=True,color=NAVY)
        d.text(x+1,py+30,pw-2,det,fs=90,h=11)
        if i<3: d.arrow(x+pw+0.3,py+20,x+pw+gap-0.3,py+20,width=8)
    d.box(1+3*(pw+gap)+3,py+12,16,14,"",fill="#EAF2FA",stroke=NAVY,shape="cylinder")
    d.arrow(149.5,54,71,57.5,color=BLUE_D,width=4,dashed=True)
    d.text(90,54.8,30,"search the index",fs=90,italic=True,color=BLUE_D)
    d.arrow(71,57.5,71,61.8,color=BLUE_D,width=5)
    d.box(1,62,168,52,"",fill="#FDF6EC",stroke=PEACH[1],dashed=True)
    d.text(4,63.5,110,"(b)  Online answering — per question, CPU only",fs=100,bold=True,color=NAVY,align="left")
    steps=[("5 · Question","500 questions\nseed 42"),("6 · Embed","MiniLM · 384-d"),
           ("7 · Retrieve","top-1 → generator\nRecall@1 80.2%"),("8 · Prompt","instruction + chunk\n+ question"),
           ("9 · Generate","SmolLM2-1.7B FP32\ngreedy ≤32 tokens"),("10 · Answer","EM 37.2% · F1 0.5179\n10.98 s / question")]
    opw,ogap=26,2.4
    for i,(t,det) in enumerate(steps):
        x=1+i*(opw+ogap)
        d.box(x,70.5,opw,41.5,"",fill="white",stroke=PEACH[1],dashed=True)
        d.text(x,71.5,opw,t,fs=95,bold=True,color=NAVY)
        d.text(x+1,98,opw-2,det,fs=90,h=11)
        if i<5: d.arrow(x+opw+0.2,89,x+opw+ogap-0.2,89,width=6)
    d.box(1,116,168,10.5,"Intel Core i7-10610U · 16 GB RAM · 4 threads · no GPU · no server · no API",
          fill="#EEF3F8",stroke="#84A9C9",fs=95,bold=True,color=NAVY)
    d.save("Figure1_TinyRAG_Architecture_v9.drawio")

def drawio2():
    d=D(121)
    d.box(1,1,168,13,"Shared protocol — same 500 SQuAD questions (seed 42), one component changes at a time\n447 passages · 1,024-char chunks · top-1 (default) · greedy ≤32 tokens · EM / Token F1",
          fill=BLUE[0],stroke=BLUE[1],fs=95,bold=True,color=NAVY)
    cols=[(4,32,"Condition"),(36,36,"Context / retriever"),(72,28,"Reader"),(100,26,"Hardware"),(126,43,"What it isolates")]
    d.box(1,16,168,7,"",fill=NAVY,stroke=NAVY,shape="rect")
    for x,w,lab in cols: d.text(x+2,17, w-2,lab,fs=95,bold=True,color="#FFFFFF",align="left")
    rows=[("1. No-RAG baseline","none (removed)","SmolLM2-1.7B","CPU orig. + T4","model knowledge unaided",BLUE),
          ("2. TinyRAG (MiniLM)","dense top-1 chunk","SmolLM2-1.7B","CPU orig. + T4","value of evidence",BLUE),
          ("3. Gold passage","whole gold passage","SmolLM2-1.7B","T4 GPU rerun","retrieval ceiling",MINT),
          ("4. Random passage","seeded non-gold","SmolLM2-1.7B","T4 GPU rerun","relevant vs any text",MINT),
          ("5. BM25 top-1","sparse lexical top-1","SmolLM2-1.7B","T4 GPU rerun","lexical vs dense",LAV),
          ("6. Extractive reader","dense top-1 chunk","extractive span*","T4 + CPU prof.","generation vs extraction",LAV),
          ("7. Quantised Q4_K_M","dense top-1 chunk","SmolLM2 Q4","VM CPU only","precision vs cost",LAV)]
    for i,(cond,ctx,reader,hw,iso,(fill,bd)) in enumerate(rows):
        y=23.8+i*9.6
        d.box(1,y,168,8.8,"",fill=fill,stroke=bd)
        for (x,w,_),v in zip(cols,[cond,ctx,reader,hw,iso]):
            d.text(x+2,y+2,w-3,v,fs=95 if x==4 else 90,bold=(x==4),
                   color=NAVY if x==4 else INK,align="left")
    d.box(1,102.7,168,16.5,"Hardware separation — never mixed: original CPU run · diagnostic T4 GPU (quality only) · CPU profiling (shared VM CPU)",
          fill=PEACH[0],stroke=PEACH[1],fs=95,bold=True,color=NAVY)
    d.save("Figure2_Evaluation_Design_v5.drawio")

def drawio_chart(name,h,title,notes):
    d=D(h)
    d.text(10,4,150,title,fs=110,bold=True,color=NAVY)
    d.box(10,16,150,h-40,"",fill="white",stroke="#8AA0B4",shape="rect")
    d.text(10,h-22,150,notes,fs=90,color=GREY,h=18)
    d.save(name)

if __name__=="__main__":
    figure1(); figure2(); figure3(); figure4(); figure5()
    drawio1(); drawio2()
    drawio_chart("Figure3_Retrieval_Results_v5.drawio",92,"Retrieval recall and MRR by chunk size",
                 "Recall@1/5/10: 512ch 72.8/93.6/95.2, 768ch 76.4/94.0/97.0, 1024ch* 80.2/95.2/97.2, BM25 at 1024ch 84.2/95.6/97.4. MRR untruncated: 0.819/0.846/0.870/0.896. Point estimates; 95% CIs Table 3. PNG is authoritative chart.")
    drawio_chart("Figure4_EndToEnd_Results_v5.drawio",104,"End-to-end results, original CPU run",
                 "No-RAG vs TinyRAG: EM 5.4 vs 37.2 (+31.8, CI 27.6-36.0), F1 0.1205 vs 0.5179, mean time 7.55 vs 10.98 s/q. Panel d: Recall@1 80.2 vs EM 37.2 (43.0-pt gap). PNG is authoritative chart.")
    drawio_chart("Figure5_Corpus_Scaling_v5.drawio",88,"Retrieval under corpus scaling",
                 "Recall@1 at 447/2067/10000/20958: Hybrid 87.8/75.2/72.2/70.6, BM25 84.2/76.4/73.2/70.0, MiniLM 80.2/64.2/57.8/55.6. Recall@5: Hybrid 97.4/94.0/90.8/87.8, BM25 95.6/93.2/89.4/88.4, MiniLM 95.2/87.0/84.4/81.4. Y-axes truncated. PNG is authoritative chart.")
