// One launch for all that a layer does for one token besides its routed experts: see kernels/hy4crew.h, whose structures these are.
// It is for passes of a single token with matrices in Q8_0; `eval_batch` does everything else step by step.

const CREW_RING: usize = 64;
const ROW_F32: i32 = 1;
const ROW_GLU: i32 = 2;
const ROW_INDEX: i32 = 4;
const ROW_COUNT: i32 = 8;
const CREW_WORDS: usize = 64;
/// So many experts at most come over PCIe while a layer's matrices are read.
const HAULS: usize = 8;
#[repr(C)] #[derive(Clone, Copy, Default)] struct RowJob { w: Ptr, s: Ptr, w2: Ptr, s2: Ptr, x: Ptr, y: Ptr, add: Ptr, scale: f32, k: i32, rows: i32, kind: i32, each: i32, segs: i32 }
impl RowJob {
    /// Portions of about 8 KiB: small enough that all waves finish together, large enough that fetching the next one costs nothing.
    fn portioned(mut self) -> RowJob {
        (self.each, self.segs) = (1, 1);
        if self.rows == 0 || self.kind & (ROW_F32 | ROW_GLU) != 0 { return self; }
        self.segs = (self.k / 4096).max(1);
        self.each = if self.segs > 1 { 2 } else { [8, 4, 2].into_iter().find(|n| n * self.k <= 8192 && self.rows % n == 0).unwrap_or(2) };
        self
    }
}
#[repr(C)] #[derive(Clone, Copy, Default)] struct HcHalf { func: Ptr, scale: Ptr, base: Ptr, norm: Ptr }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct FrontLayer {
    up: RowJob, first: [RowJob; 6], second: [RowJob; 4], output: RowJob, third: [RowJob; 3], down: RowJob,
    attn: HcHalf, ffn: HcHalf,
    before_norm: Ptr, post_norm: Ptr, q_norm: Ptr, kv_norm: Ptr, k_norm: Ptr, ape: Ptr, pool_norm: Ptr, sinks: Ptr, expert_bias: Ptr,
    kw: Ptr, ks: Ptr, vw: Ptr, vs: Ptr, turns: Ptr,
    st: Ptr, xn: Ptr, xl: Ptr, mix1: Ptr, mix2: Ptr, lat_out: Ptr, routed: Ptr, expert_out: Ptr, qr_raw: Ptr, qr: Ptr, qraw: Ptr, qcur: Ptr, kvraw: Ptr, lat: Ptr, gate: Ptr, attn_out: Ptr,
    ik_raw: Ptr, ik: Ptr, iq: Ptr, iw: Ptr, scores: Ptr, logits: Ptr, latf: Ptr, now: Ptr,
    route: Ptr, cells: Ptr, pools: Ptr, mask: Ptr, pool_pos: Ptr, table: Ptr, was: Ptr, next: Ptr, bias: Ptr,
    heads: i32, sparse: i32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct FrontArgs {
    f: Ptr, meet: Ptr, clock: Ptr, kv: Ptr, idx: Ptr, pool: Ptr, cpu: Ptr, flag: Ptr, mail: Ptr, hint: Ptr,
    turn: u32, todo: u32, seq: u32, before: u32,
    pos: i32, start: i32, p: [i32; 3], mrope: i32, new_pool: i32,
    tail: [u32; 4], cpu_us: f32, gpu_us: f32, begin_us: f32,
    size: u32, hauls: u32, sure: u32,
    ram: Ptr, haul: Ptr,
    marks: Ptr,
}
/// What a launch does: the end of the layer before; this layer's attention and the input of its second half; its routing and shared expert.
const END: u32 = 1;
const ATTENTION: u32 = 2;
const ROUTING: u32 = 4;
/// What the launches of one pass have in common.
#[derive(Clone, Copy)] struct Front { pos: usize, start: i32, place: [i32; 3], tail: [u32; 4], mrope: i32 }
/// How many workgroups to launch (None: not tried yet, 0: the model's matrices are not for this), and the buffers that the layers' table is for.
#[derive(Default)] struct Crew { groups: Cell<Option<u32>>, turn: Cell<u32>, made: RefCell<Option<Scratch>> }

impl Engine {
    /// Whether a pass of one token may go this way. Brings the table of the layers up to date.
    fn front_ready(&self) -> bool {
        let crew = &self.near.crew;
        if crew.groups.get() == Some(0) { return false; }
        if crew.groups.get().is_none() {
            let plain = self.m.blocks.iter().enumerate().all(|(b, x)| {
                let (a, i) = (&x.attn, x.attn.indexer.as_ref());
                let mats = [&a.q_a, &a.q_b, &a.kv_a_mqa, &a.gate, &a.output].iter().all(|m| m.fmt == 0) && a.k_b.fmt == 0 && a.v_b.fmt == 0 && i.is_none_or(|i| i.attn_k.fmt == 0 && i.attn_q_b.fmt == 0);
                let Ffn::Moe(q) = &x.ffn else { return mats && b == 0 };
                mats && b > 0 && [&q.routed_down, &q.routed_up, &q.shared_gate, &q.shared_up, &q.shared_down].iter().all(|m| m.fmt == 0)
            });
            if !plain || std::env::var_os("PYROCLAST_FRONT").is_some_and(|v| v == "0") { crew.groups.set(Some(0)); return false; }
        }
        if crew.made.borrow().as_ref() != Some(&self.sc) {
            let all: Vec<FrontLayer> = (0..=BLOCKS).map(|b| self.front_layer(b)).collect();
            self.main.copy_h2d(self.sc.front, all.as_ptr() as _, std::mem::size_of_val(&all[..]));
            self.main.sync();
            *crew.made.borrow_mut() = Some(self.sc);
        }
        if crew.groups.get().is_none() {
            // One workgroup on each pair of compute units. Some drivers count pairs, others single units: how many are there at the same time?
            let units = hip::gpu().units;
            crew.groups.set(Some(units));
            self.main.zero(self.sc.meet, CREW_RING * CREW_WORDS * 4);
            let most = (0..3).map(|_| {
                let at = self.sc.meet + ((crew.turn.get() as usize * CREW_WORDS + 5) * 4) as Ptr;
                self.front(0, 0, &Front { pos: 0, start: 0, place: [0; 3], tail: [0; 4], mrope: 0 }, -1);
                let mut n = 0u32;
                self.main.copy_d2h(&mut n as *mut u32 as _, at, 4);
                self.main.sync();
                n
            }).max().unwrap();
            self.main.zero(self.sc.meet, CREW_RING * CREW_WORDS * 4);
            crew.groups.set(Some(if most > units / 2 { units } else { (units / 2).max(1) }));
            if std::env::var_os("PYROCLAST_STAMPS").is_some() { println!("  {most} workgroups at once, {units} units"); }
        }
        true
    }
    /// What layer `b` needs; layer BLOCKS is the end of the last one.
    fn front_layer(&self, b: usize) -> FrontLayer {
        let mut f = self.front_jobs(b);
        for j in [&mut f.up, &mut f.output, &mut f.down].into_iter().chain(&mut f.first).chain(&mut f.second).chain(&mut f.third) { *j = j.portioned(); }
        f
    }
    fn front_jobs(&self, b: usize) -> FrontLayer {
        let (m, sc) = (&self.m, &self.sc);
        let moe = |b: usize| match m.blocks.get(b).map(|x| &x.ffn) { Some(Ffn::Moe(q)) => Some(q), _ => None };
        let job = |w: &model::Mat, x: Ptr, y: Ptr, k: usize, rows: usize| RowJob { w: w.w, s: w.s, x, y, scale: 1.0, k: k as i32, rows: rows as i32, ..RowJob::default() };
        let mut f = FrontLayer {
            turns: sc.turns_swa, st: sc.st, xn: sc.xn, xl: sc.cur_h, mix1: sc.mix1, mix2: sc.mix2, lat_out: sc.lat_out, routed: sc.routed_full, expert_out: sc.expert_out,
            qr_raw: sc.qr_raw, qr: sc.qr, qraw: sc.qraw, qcur: sc.qcur, kvraw: sc.kvraw, lat: sc.attn_lat, gate: sc.gate_logits, attn_out: sc.attn_out,
            ik_raw: sc.idx_ik_raw, ik: sc.idx_ik, iq: sc.idx_q, iw: sc.idx_w, scores: sc.scores, logits: sc.route_logits, latf: sc.latf,
            route: sc.route, pools: sc.pool_cells, mask: sc.pool_mask, pool_pos: sc.pool_pos, ..FrontLayer::default()
        };
        if let Some(q) = b.checked_sub(1).and_then(moe) {
            f.up = RowJob { add: sc.shared_out, ..job(&q.routed_up, sc.lat_out, sc.routed_full, LATENT, H) };
            f.before_norm = m.blocks[b - 1].post_ffw_norm;
        }
        let Some(x) = m.blocks.get(b) else { return f };
        let (a, sparse, heads) = (&x.attn, model::is_sparse(b), model::head_count(b));
        let wide = heads * VAL_MLA;
        f.first[5] = job(&a.gate, sc.xn, sc.gate_logits, H, wide);
        f.first[1] = job(&a.q_a, sc.xn, sc.qr_raw, H, QR);
        f.first[2] = job(&a.kv_a_mqa, sc.xn, sc.kvraw, H, KEY_LEN);
        f.second[0] = job(&a.q_b, sc.qr, sc.qraw, QR, heads * KEY_MLA);
        f.output = job(&a.output, sc.attn_lat, sc.attn_out, wide, H);
        let half = |h: &model::Half, norm: Ptr| HcHalf { func: h.func, scale: h.scale, base: h.base, norm };
        (f.attn, f.ffn) = (half(&x.hc_attn, a.norm), half(&x.hc_ffn, x.ffn_norm));
        (f.post_norm, f.q_norm, f.kv_norm, f.sinks) = (a.post_norm, a.q_a_norm, a.kv_a_norm, a.sinks);
        (f.kw, f.ks, f.vw, f.vs) = (a.k_b.w, a.k_b.s, a.v_b.w, a.v_b.s);
        (f.heads, f.sparse) = (heads as i32, sparse as i32);
        if let (true, Some(ix)) = (sparse, a.indexer.as_ref()) {
            f.turns = sc.turns_sparse;
            f.first[3] = job(&ix.attn_k, sc.xn, sc.idx_ik_raw, H, INDEXER_KEY);
            f.first[4] = RowJob { w: ix.proj, x: sc.xn, y: sc.idx_w, scale: 1.0 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt(), k: H as i32, rows: INDEXER_HEADS as i32, kind: ROW_F32, ..RowJob::default() };
            f.second[1] = job(&ix.attn_q_b, sc.qr, sc.idx_q, QR, INDEXER_HEADS * INDEXER_KEY);
            for (i, (q, plain)) in [(&ix.comp_value, ix.comp_value_f32), (&ix.comp_gate, ix.comp_gate_f32)].into_iter().enumerate() {
                let y = (i * INDEXER_KEY) as Ptr; // within the token's row, see ROW_INDEX
                f.second[2 + i] = RowJob { kind: ROW_INDEX | if plain != 0 { ROW_F32 } else { 0 }, w: if plain != 0 { plain } else { q.w }, ..job(q, sc.idx_ik, y, INDEXER_KEY, INDEXER_KEY) };
            }
            (f.k_norm, f.ape, f.pool_norm) = (ix.k_norm, ix.comp_ape, ix.comp_norm);
            f.cells = sc.snap + (sparse_index(b).unwrap() * VT * TOP_K * 4) as Ptr;
        }
        if let Some(q) = moe(b) {
            let mi = b - 1;
            f.third[2] = RowJob { w2: q.shared_up.w, s2: q.shared_up.s, kind: ROW_GLU, ..job(&q.shared_gate, sc.xn, sc.shared_mid, H, M) };
            f.third[1] = RowJob { kind: ROW_COUNT, ..job(&q.routed_down, sc.xn, sc.latf, H, LATENT) };
            f.third[0] = RowJob { w: q.router, x: sc.xn, y: sc.route_logits, scale: 1.0, k: H as i32, rows: EXPERTS as i32, kind: ROW_F32 | ROW_COUNT, ..RowJob::default() };
            f.down = job(&q.shared_down, sc.shared_mid, sc.shared_out, M, H);
            (f.expert_bias, f.table) = (q.bias, self.table + (mi * EXPERTS * 4) as Ptr);
            if mi > 0 {
                // the look at this layer's experts, and what the one at the layer before was off by
                let ((bias, was), (next, now)) = (self.foreseen(mi - 1), self.foreseen(mi));
                (f.bias, f.was, f.next, f.now) = (bias, if mi > 1 { was } else { 0 }, next, now);
                f.first[0] = RowJob { x: sc.cur_h, y: now, ..f.third[0] };
            }
        }
        f
    }
    /// Queues the launch for layer `b`. `new_pool`: the indexer's pool that the token before has made complete, or -1.
    fn front(&self, b: usize, todo: u32, t: &Front, new_pool: i32) {
        let (sc, crew) = (&self.sc, &self.near.crew);
        let turn = crew.turn.get();
        crew.turn.set((turn + 1) % CREW_RING as u32);
        let (sparse, i) = (b < BLOCKS && model::is_sparse(b), sparse_index(b).unwrap_or(0));
        let share = self.share.unwrap_or(Share { begin: 1e9, ..Share::default() });
        let mail = |mi: usize| self.mails as Ptr + (mi * VT * MAIL) as Ptr;
        let mut a = FrontArgs {
            f: sc.front + (b * std::mem::size_of::<FrontLayer>()) as Ptr, meet: sc.meet, turn, todo,
            kv: self.kv_base(b.min(BLOCKS - 1)), idx: self.idx_base(i), pool: self.pool_base(i),
            pos: t.pos as i32, start: t.start, p: t.place, mrope: t.mrope, new_pool, tail: t.tail,
            cpu_us: share.cpu, gpu_us: share.gpu, begin_us: share.begin, ..FrontArgs::default()
        };
        if b >= 2 {
            let mi = b - 2;
            (a.cpu, a.flag, a.before) = (self.replies as Ptr + (mi * VT * XO * 4) as Ptr, self.reply_flags as Ptr + (mi * 64) as Ptr, seq_of(self.step, mi));
            if b < BLOCKS && todo & ATTENTION != 0 { a.hint = mail(mi) + HINT as Ptr; }
        }
        if let (Some(h), true) = (self.share, b > 2 && todo & (ATTENTION | ROUTING) == ATTENTION | ROUTING) {
            static WANT: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
            (a.hauls, a.sure) = *WANT.get_or_init(|| { let v: Vec<u32> = std::env::var("PYROCLAST_HAUL").unwrap_or("0,0".into()).split(',').map(|x| x.parse().unwrap()).collect(); (v[0].min(HAULS as u32), v[1]) });
            (a.ram, a.haul, a.size) = (h.ram, sc.haul, self.place((b - 1) * EXPERTS) as u32);
        }
        if todo & ROUTING != 0 { (a.mail, a.seq) = (mail(b - 1), seq_of(self.step, b - 1)); }
        if let (Some(h), true) = (stamps(), todo != 0) {
            // the kernel writes the clock at every meeting: as if each step between two were a launch
            let mut l = STAMPED.lock().unwrap();
            a.clock = p((h + l.len() * 8) as *mut u8);
            if b < BLOCKS { a.marks = p((h + (1 << 20) - 8192 + b * 128) as *mut u8); }
            l.push("the threads arrive");
            if todo & END != 0 { l.extend(["waiting for the CPU's experts", "ffn end"]); }
            if todo & ATTENTION != 0 {
                l.extend(["streams", "gate, q_a, kv_a, look ahead", "norms, key", "q_b, indexer's row", "k_b, turns"]);
                if sparse { l.extend(["indexer: scores", "indexer: choice"]); }
                l.extend([if sparse { "attention: sparse layers" } else { "attention: window layers" }, "output"]);
            }
            if todo & ROUTING != 0 { l.extend(["streams", "shared expert, router"]); }
        }
        self.main.launch(self.k.d_front, (crew.groups.get().unwrap_or(1), 1), 1024, &a);
        if let (Some(h), true) = (stamps(), b == 0 && self.step % 50 == 49) {
            let v = unsafe { std::slice::from_raw_parts((h + (1 << 20) - 8192) as *const u64, BLOCKS * 16) };
            for o in [0, 8] { println!("  marks {o}: {}", (1..5).map(|i| format!("{:.2}", (2..BLOCKS).map(|b| v[b * 16 + o + i].wrapping_sub(v[b * 16 + o + i - 1]) as f64).sum::<f64>() / (BLOCKS - 2) as f64 / 100.0)).collect::<Vec<_>>().join("  ")); }
        }
        if todo != 0 { self.stamp(if todo & ROUTING != 0 { "shared expert's end" } else { "streams" }); }
    }
}