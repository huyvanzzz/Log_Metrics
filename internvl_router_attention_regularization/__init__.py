"""Layerwise, length-normalized attention supervision on the original MP4 E1 router."""
ALPHAS = (0.001,0.01,0.1)
BETAS = (0.0001,0.001,0.01)
LENGTH_EDGES = (8,16,32,64,119)


def specifications(alphas=ALPHAS, betas=BETAS, dropout=0.1, text_control=True):
    if not alphas or not betas or any(v<=0 for v in (*alphas,*betas)):
        raise ValueError('Sweep weights must be positive; zero-weight controls are added once')
    if len(set(alphas))!=len(alphas) or len(set(betas))!=len(betas) or not 0<=dropout<1:
        raise ValueError('Use unique weights and a valid dropout rate')
    specs=[]
    def add(family,alpha=0.,beta=0.,p=0.,text_only=False):
        name=family if alpha==beta==0 else f'{family}_a{alpha:g}_b{beta:g}'
        specs.append(dict(id=name.replace('.','p'),family=family,alpha=float(alpha),beta=float(beta),
                          text_dropout=float(p),text_only=text_only))
    add('E0')
    for alpha in alphas: add('E1',alpha=alpha)
    for beta in betas: add('E2',beta=beta)
    for alpha in alphas:
        for beta in betas: add('E3',alpha=alpha,beta=beta)
    add('E4',p=dropout)
    for beta in betas: add('E5',beta=beta,p=dropout)
    if text_control: add('TXT',text_only=True)
    return specs
