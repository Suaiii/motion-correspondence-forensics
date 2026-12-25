"""Read only the archived tables and identity receipts. No model imports."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DOC = ROOT / 'research/records/2026-12-24-snn-retention/a/stability'
CONFIG = DOC / 'config.json'
CFG = json.loads(CONFIG.read_text())
PAST, A = (ROOT / CFG[k] for k in ('records', 'retention'))
B, M, OUT = PAST / 'optimization-b', PAST / 'mechanism-a', A / 'results'
SEEDS, SHARED, ARMS, DIRS, ROLES, VIEWS = (tuple(CFG[k]) for k in
    ('seeds', 'shared', 'arms', 'train', 'roles', 'views'))
N, S = CFG['panel'], len(SEEDS)
ALL = N*S
OTHER = {'H': 'W', 'W': 'H'}
CELLS = list(product(SEEDS, DIRS, ARMS))
PAIRS = (('U','P'), ('C','P'), ('U','C'))


def require(ok, what):
    if not ok:
        raise ValueError(what)


def as_count(value, denom=N):
    x = float(value)*denom
    require(abs(x-round(x)) < 1e-7, ('non-integer', x))
    return round(x)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def index(rows, columns):
    table = {tuple(row[k] for k in columns.split()): row for row in rows}
    require(len(table) == len(rows), 'duplicate row')
    return table


def tag(key):
    return '-'.join(map(str, key))


def kind(d, role):
    if role == 'real':
        return 'real'
    return 'seen' if d == role else 'held'


def error(n_pos, role):
    return n_pos if role == 'real' else N-n_pos


class Ledger:
    def __init__(self, base):
        self.base = base.resolve()
        self.files = {}

    def seal(self, path, expected=None):
        name = path.resolve().relative_to(self.base).as_posix()
        value = sha(path)
        require(expected is None or value == expected, f'SHA-256 mismatch: {name}')
        require(self.files.setdefault(name, value) == value, 'input changed during audit')
        return value

    def read(self, path, expected=None):
        self.seal(path, expected)
        return json.loads(path.read_text())

    def rows(self, path, expected, **keep):
        self.seal(path, expected)
        with path.open(newline='') as f:
            return [r for r in csv.DictReader(f) if all(r[k] == v for k,v in keep.items())]


class Evidence(Ledger):
    """Use (seed, training source, arm, physical role, view) as the error key."""
    def __init__(self):
        super().__init__(ROOT)
        self.seal(CONFIG)
        self.seal(DOC/'PROTOCOL.md')
        anchors = CFG['anchors']
        self.ctl = self.read(PAST/'joint-ab/ROUND_TRANSFER_20261215.json', anchors['transfer'])
        self.b4 = self.read(B/'B4_RECEIPT.json', anchors['b4'])
        self.r2 = self.read(M/'AR2_FINAL_RECEIPT_20261216.json', anchors['ar2'])
        self.r7 = self.read(M/'ar7/receipt.json', anchors['ar7'])
        self.ret = self.read(OUT/'receipt.json', anchors['retention'])
        self.cfg7 = self.read(M/'AR7_CONFIG_20261223.json', self.r7['manifest']['config_sha256'])
        self.cfga = self.read(A/'config.json', self.ret['inputs']['snapshot']['config_sha256'])
        for path, key in [(M/'ar7','ar7'), (OUT,'retention')]:
            info = self.read(path/'exit.json')
            require(info['exit_code'] == 0 and info['receipt_sha256'] == anchors[key], key)
        c = self.ctl
        require((N,S,SHARED,DIRS,ARMS,VIEWS,ROLES) == (989,14,(101,103,107),('H','W'),
                ('i1d1','i1d0'), ('original','crf32'), ('real','HunyuanVideo','Wan2.1')), 'design')
        require(c['seeds'] == self.b4['seeds'] == list(SEEDS) and SEEDS[:3] == SHARED and
                c['calibration'] == CFG['calibration'] == 400 and c['primary_panel'] == N and
                c['strict_greater_ranks']['0.05'] == CFG['rank'] == 21 and CFG['strict_greater'] and
                not CFG['training'] and not CFG['inference'] and
                all(c['target'][OTHER[d]] == CFG['held'][d] for d in DIRS), 'scope')
        require(self.cfg7['views'] == 'original' and self.r7['conditions'][0] == 'T0' and
                self.ret['conditions'] == ['U','P','C'] and self.cfga['seeds'] == list(SHARED) and
                self.r2['views'] == ['original','crf23','crf32'], 'view identity')
        self.roots = dict(b4=self.b4['run'], ar2=c['AR2']['output_run'],
              ar7=str(Path(self.cfg7['contract']['run_root'])/self.cfg7['contract']['A']['output']/
                      self.r7['manifest']['commit']), retention=str(Path(self.cfga['run'])/self.ret['commit']))
        require(self.roots['b4'] == c['read_only']['input_run'] and
                str(Path(CFG['project'])/self.roots['ar2']) == self.r2['run'], 'source roots')
        self.cuts, self.errors, self.swaps = {}, {}, {}
        self.read_b4()
        self.read_ar2()
        self.check_shared()
        self.check_total()

    def read_b4(self):
        archive = self.read(B/'B4_ARCHIVE_20261214.json')['exports']
        require(archive['B4_RECEIPT.json'] == CFG['anchors']['b4'], 'B4 receipt')
        raw = self.rows(B/'B4_989_PER_SEED.csv', archive['B4_989_PER_SEED.csv'], family='cells')
        tab = index(raw, 'seed condition metric')
        weights = []
        for s,d,a in CELLS:
            key = s,d,a
            ref = self.b4['models'][tag(key)+'-D']
            require((ref['seed'],ref['direction'],ref['arm'],ref['regime'],ref['view_order']) ==
                    (*key,'D','original-only') and ref['config_sha256'] == self.ctl['read_only']['b4_config_sha256'], tag(key))
            weights.append(ref['checkpoint_sha256'])
            self.cuts[key] = ref['cutoffs'][0]
            for role, name in zip(('real','H','W'), ('real','hunyuan','wan')):
                x = tab[str(s),f'{d}|{a}|D|original',f'0.05|fixed|{name}']['value']
                self.errors[s,d,a,role,'original'] = error(as_count(x), role)
        require(hashlib.sha256(''.join(weights).encode()).hexdigest() == self.r2['ordered_weight_sha256']
                == self.ctl['read_only']['weights_sha256_of_concatenated_hex'], '56 checkpoint identities')

    def read_ar2(self):
        seal = self.read(M/'AR2_TABLE_EXPORT_20261216.json')
        require(seal['results_sha256'] == self.r2['sha256']['results.json'], 'A-R2 receipt')
        changes = self.rows(M/'AR2_PER_SEED_IDENTITIES_20261216.csv', seal['per_seed_identities']['sha256'],
                            panel=str(N), view='crf32')
        identities = index(changes, 'seed arm target')
        require(len(identities)==56, 'A-R2 per-seed losses')
        for s,d,a in CELLS:
            for role in DIRS:
                row = identities[str(s),a,role]
                same, cross = (as_count(row[k]) for k in ('L_same','L_cross'))
                require(cross-same == as_count(row['J_registered']), 'loss sign')
                misses = self.errors[s,d,a,role,'original'] + (same if role == d else cross)
                require(0 <= misses <= N, 'miss count')
                self.errors[s,d,a,role,'crf32'] = misses
        rows = self.rows(M/'AR2_OPERATING_POINTS_20261216.csv', seal['operating_points']['sha256'],
                         panel=str(N), workpoint='fixed0.05')
        tbl = index(rows, 'train_source arm role view')
        for d,a,role in product(DIRS,ARMS,('real','H','W')):
            k = d,a,self.ctl['target'].get(role,role)
            before, after = [tbl[k+(v,)] for v in VIEWS]
            cnt = tuple(int(after[f+'_count']) for f in ('new_error','corrected','persistent_error','persistent_correct'))
            add, fix, both, neither = cnt
            require(sum(cnt) == int(after['transition_denominator']) == ALL and min(cnt)>=0, 'four cells')
            for x,err in ((before, both+fix), (after,both+add)):
                pos = as_count(x['rate_point'],ALL)
                require(int(x['denominator']) == ALL and (pos if role=='real' else ALL-pos)==err, 'A-R2 sums')
            self.swaps[d,a,role] = cnt

    def check_shared(self):
        t0 = index(self.rows(M/'ar7/endpoints.csv',self.r7['stats']['exports']['endpoints']['sha256'],
                             panel=str(N),method='T0'), 'seed source arm')
        def rows(name, **filters):
            return self.rows(OUT/(name+'.csv'),self.ret['stats']['tables'][name]['sha256'],**filters)
        opts = dict(panel=str(N), mode='fixed5')
        endpoints = index(rows('endpoints',**opts),'seed train arm condition')
        swaps = index(rows('exchanges',**opts),'seed train arm before after')
        matches = index(rows('matches'),'seed train arm group')
        self.balance = index(rows('balance'),'train arm role')
        require([len(x) for x in (t0,endpoints,swaps,matches,self.balance)] == [12,36,36,84,12], 'shared tables')
        self.replay, self.exchange, self.flags = {},{},{}
        for s,d,a in product(SHARED,DIRS,ARMS):
            key, text = (s,d,a), (str(s),d,a)
            x, y = self.r7['models'][tag(key)], self.ret['models'][tag(key)]
            b = self.b4['models'][tag(key)+'-D']
            require(x['checkpoint_sha256']==y['checkpoint_sha256']==b['checkpoint_sha256'] and
                    x['state_sha256']==y['state_sha256'] and x['archive_sha256']==b['scores_sha256'] and
                    x['unchanged'] and y['unchanged'] and float(t0[text]['cut5'])==self.cuts[key], 'R7 / A identity')
            for role,col in zip(('real',d,OTHER[d]), ('fpr','seen','held')):
                e = error(as_count(t0[text]['0.05|fixed|'+col]), role)
                require(e==self.errors[(*key,role,'original')], 'R7 T0')
            for cond in ('U','P','C'):
                r = endpoints[text+(cond,)]
                require(int(r['n_per_role'])==N and abs(float(r['threshold'])-self.cuts[key])<1e-6, 'U/P/C threshold')
                for role,col in zip(('real',d,OTHER[d]),('fp','seen_hit','held_hit')):
                    e = error(int(r[col]),role)
                    self.replay[(*key,role,cond)] = e
                    if cond=='U':
                        require(self.errors.setdefault((*key,role,'crf32'),e)==e, 'U / CRF32')
            for u,v in PAIRS:
                r = swaps[text+(u,v)]
                require([int(r[m+'_n']) for m in ('real','seen','held')]==[N]*3 and int(r['denominator'])==2*N,'swap denominator')
                for role,add,fix in [('real','fp_added','fp_corrected'),(d,'seen_lost','seen_found'),(OTHER[d],'held_lost','held_found')]:
                    bad, good = int(r[add]),int(r[fix])
                    require(bad-good==self.replay[(*key,role,v)]-self.replay[(*key,role,u)], 'A transition')
                    self.exchange[(*key,role,u,v)]=bad,good
                require(int(r['net'])==int(r['held_found'])-int(r['held_lost'])+int(r['fp_corrected'])-int(r['fp_added']), 'net')
            flags = 0
            for i in range(7):
                r = matches[text+(str(i),)]
                warn = float(r['abs_smd'])>0.25 or not 0.8<=float(r['sd_ratio'])<=1.25
                require(warn==int(r['activity_flag']), 'activity balance')
                flags += warn
            self.flags[key] = flags
        for (d,a,role),r in self.balance.items():
            require(int(r['activity_flags'])==sum(self.flags[s,d,a] for s in SHARED), 'activity flags')

    def check_total(self):
        for (d,a,role),(add,fix,old,_) in self.swaps.items():
            for view, expected in zip(VIEWS,(old+fix,old+add)):
                cells = [self.errors.get((s,d,a,role,view)) for s in SEEDS]
                if None in cells:
                    require(role=='real' and view=='crf32' and cells.count(None)==11,'unknown margins')
                else:
                    require(sum(cells)==expected, (d,a,role,view,expected,cells))
