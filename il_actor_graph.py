"""Plot the shared actor after checking the published BC and MAPPO state dicts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import torch
from mappo import MAPPO, ACTION_SIZES

OUT = Path(__file__).resolve().parent / 'results_bc5'


def architecture():
    model = MAPPO(29, 101)
    for p in (OUT / 'models').glob('*.pt'):
        ck = torch.load(p, map_location='cpu', weights_only=True)
        model.actor.load_state_dict(ck['actor'])
        model.critic.load_state_dict(ck['critic'])
    assert tuple(ACTION_SIZES) == (13, 9, 2, 2)
    for net, dims in [(model.actor, [29, 64, 64, 26]), (model.critic, [101, 64, 64, 1])]:
        assert len(net) == 5 and all(isinstance(net[i], torch.nn.Tanh) for i in (1, 3))
        assert [(layer.in_features,layer.out_features) for layer in net[::2]] == list(zip(dims,dims[1:]))
    return sum(p.numel() for p in model.actor.parameters())


def draw():
    count = architecture()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei','Source Han Sans CN'] if f in fonts)
    plt.rcParams.update({'font.family':font,'svg.fonttype':'path','svg.hashsalt':'team-actor'})
    fig = plt.figure(figsize=(16, 8.2), facecolor='white')
    ax = fig.add_axes([0,0,1,1], xlim=(0,1600), ylim=(820,0))
    ax.axis('off')
    ink,grey,blue,teal,wire = '#152F49','#4B6680','#215FBF','#007566','#8197AE'
    def label(x,y,s,size=14,c=ink,bold=False,align='left'):
        ax.text(x,y,s,fontsize=size,color=c,weight='bold' if bold else 'normal',ha=align,va='center')
    def card(x,y,w,h,fc,ec='none',r=13):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                                     facecolor=fc,edgecolor=ec,linewidth=1.1))
    def line(x,y,u,v,c=wire):
        ax.plot([x,u],[y,v],color=c,lw=1.4,solid_capstyle='round')
    def arrow(x,y,u,v,c=wire):
        ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=14,
                                     shrinkA=0,shrinkB=0,color=c,lw=1.5))
    label(52,58,'5v5   /   共享 Actor 如何为每架飞机选动作',25,ink,True)
    label(1545,58,f'J0   +   J1      /      {count:,} 个 Actor 参数',14,blue,True,'right')
    label(53,112,'行为克隆先学习教师动作，MAPPO 再用对局结果微调同一网络。存活飞机共享权重，各自根据局部观测决策。',14.5,grey)
    line(53,151,1547,151,'#DCE6F1')
    for x,s in [(53,'01    单机观测'),(405,'02    共享全连接网络'),(1020,'03    分组决策'),(1328,'04    单机动作')]:
        label(x,198,s,14,grey,True)
    card(52,243,290,302,'#F0F5FB')
    label(76,286,'29 维局部输入',17,ink,True)
    for i,(s,n) in enumerate([('自身与相对态势',12),('最近敌机',9),('最近队友',5),('剩余时间、机型、存活',3)]):
        y=344+49*i
        label(76,y,s,12.5)
        label(316,y,str(n),14,blue,True,'right')
        if i<3:line(76,y+24,316,y+24,'#D8E4F2')
    arrow(342,394,399,394)
    for i,(x,n,sub) in enumerate([(405,64,'Tanh'),(605,64,'Tanh'),(805,26,'logits')]):
        card(x,320,152,148,'#205AB0' if i<2 else '#163E73')
        label(x+76,355,'全连接',13,'#E3EEFF',False,'center')
        label(x+76,395,str(n),23,'white',True,'center')
        label(x+76,438,sub,12.5,'#E3EEFF',False,'center')
        if i<2:arrow(x+152,394,x+193,394)
    label(681,505,'单个输出层按动作类型拆成四组',12.5,grey,False,'center')
    line(957,394,986,394)
    line(986,274,986,514)
    line(1290,274,1290,514)
    for i,(s,n) in enumerate(zip(['转向','速度','机炮','导弹'],ACTION_SIZES)):
        y=274+i*80
        arrow(986,y,1014,y)
        card(1020,y-30,237,60,'#E5F6F2')
        label(1041,y,s,14,teal,True)
        label(1236,y,f'{n} 档' if i<2 else '开 / 关',13,teal,False,'right')
        line(1257,y,1290,y)
    arrow(1290,394,1322,394)
    card(1328,291,218,206,'#F0F5FB')
    label(1437,334,'4 个动作分量',16,ink,True,'center')
    label(1437,387,'逐组随机采样',13,grey,False,'center')
    label(1437,428,'或取最高分项',13,grey,False,'center')
    label(53,598,'动作掩码',13,ink,True)
    label(173,598,'AC2 的导弹动作固定为 0，该分量不参与损失与熵计算。已阵亡飞机不参与策略更新。',13,grey)
    card(52,650,1494,123,'#F5F2FA')
    label(77,688,'仅训练时使用',14,'#674690',True)
    label(77,730,'集中式 Critic',14,'#674690',True)
    line(258,672,258,751,'#D6CDE6')
    for x,s in [(290,'全局状态 101 维'),(542,'64 + Tanh'),(740,'64 + Tanh'),(934,'团队价值 V(s)')]:
        label(x,710,s,14,ink,True)
    for x,k in [(469,523),(672,720),(868,914),(1093,1141)]:
        arrow(x,710,k,710,'#9077AE')
    label(1165,687,'结合团队回报计算优势',13,ink,True)
    label(1165,730,'同一步的存活飞机共享优势',13,grey)
    fig.savefig(OUT/'actor.png',dpi=140)
    fig.savefig(OUT/'actor.svg',metadata={'Date':None})
    svg = OUT / 'actor.svg'
    svg.write_text(''.join(line.rstrip() + '\n' for line in svg.read_text(encoding='utf-8').splitlines()),
                   encoding='utf-8', newline='\n')
    plt.close(fig)

if __name__=='__main__':
    draw()
