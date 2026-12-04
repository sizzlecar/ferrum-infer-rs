use super::*;
impl Builder {
    pub(super) fn attention(
        &mut self,
        label: &str,
        q: Id,
        k: Id,
        v: Id,
        query: u64,
        keys: u64,
    ) -> Result<Id, VNextError> {
        self.attention_with(self.attention_profile, label, q, k, v, query, keys)
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_with(
        &mut self,
        profile: WanAttentionProfile,
        label: &str,
        q: Id,
        k: Id,
        v: Id,
        query: u64,
        keys: u64,
    ) -> Result<Id, VNextError> {
        let scale = CanonicalRational::from_decimal_str(
            &((1. / (HEAD_DIM as f64).sqrt()) as f32).to_string(),
        )?;
        self.emit(
            label,
            match profile {
                WanAttentionProfile::Bf16Sdpa => CROSS_ATTENTION_FUSED_BF16_OPERATION_ID,
                WanAttentionProfile::SageDenseV1 => SAGE_DENSE_ATTENTION_BF16_OPERATION_ID,
            },
            vec![q, k, v],
            &[query, WIDTH],
            vec![
                ("batch", uint(1)),
                ("head_dim", uint(HEAD_DIM)),
                ("scale", SemanticValue::Rational(scale)),
                ("key_run_counts", list(1)),
                ("key_run_lengths", list(keys)),
                ("key_run_valid", list(1)),
            ],
        )
    }
    pub(super) fn residual(
        &mut self,
        label: &str,
        base: Id,
        p: Id,
        update: Id,
        gate: u64,
        rows: u64,
    ) -> Result<Id, VNextError> {
        let gate = self.gather(&format!("{label}.gate"), p, gate, 1, 0, WIDTH)?;
        self.emit(
            label,
            ADDCMUL_FMA_BF16_OPERATION_ID,
            vec![base, gate, update],
            &[rows, WIDTH],
            vec![("broadcast", SemanticValue::Text("row".into()))],
        )
    }
    pub(super) fn concat(
        &mut self,
        label: &str,
        a: Id,
        b: Id,
        rows: u64,
    ) -> Result<Id, VNextError> {
        self.emit(
            label,
            BATCHED_ROW_CONCAT_BF16_OPERATION_ID,
            vec![a, b],
            &[rows, WIDTH],
            vec![("batch", uint(1))],
        )
    }
    pub(super) fn gen_self(
        &mut self,
        q: Id,
        k: Id,
        mut v: Id,
        grid: WanPatchGrid,
        pose: bool,
        strength: f32,
    ) -> Result<Id, VNextError> {
        let hw = u64::from(grid.height) * u64::from(grid.width);
        let rows = grid.rows().map_err(invalid)?;
        if strength != 1.0 {
            let r = self.gather("reference_v", v.clone(), 0, hw, 1, WIDTH)?;
            let float = self.emit_type(
                "reference_v_float",
                CAST_BF16_TO_F32_OPERATION_ID,
                vec![r],
                &[hw, WIDTH],
                vec![],
                ElementType::F32,
            )?;
            let scale = self.input(REF_SCALE, &[hw, WIDTH], ElementType::F32)?;
            let scaled = self.emit_type(
                "reference_scaled_float",
                MULTIPLY_F32_OPERATION_ID,
                vec![float, scale],
                &[hw, WIDTH],
                vec![],
                ElementType::F32,
            )?;
            let scaled = self.emit(
                "reference_scaled",
                CAST_F32_TO_BF16_OPERATION_ID,
                vec![scaled],
                &[hw, WIDTH],
                vec![],
            )?;
            if rows > hw {
                let tail = self.gather("generation_v_tail", v, hw, rows - hw, 1, WIDTH)?;
                v = self.concat("generation_v", scaled, tail, rows)?;
            } else {
                v = scaled;
            }
        }
        if !pose {
            return self.attention("self_attention", q, k, v, rows, rows);
        }
        let pk = self.input(POSE_K, &[rows - hw, WIDTH], ElementType::Bf16)?;
        let pv = self.input(POSE_V, &[rows - hw, WIDTH], ElementType::Bf16)?;
        if self.shared_prefix_attention {
            let scale = CanonicalRational::from_decimal_str(
                &((1. / (HEAD_DIM as f64).sqrt()) as f32).to_string(),
            )?;
            return self.emit(
                "grouped_self_attention",
                match self.attention_profile {
                    WanAttentionProfile::Bf16Sdpa => SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID,
                    WanAttentionProfile::SageDenseV1 => {
                        SAGE_DENSE_SHARED_PREFIX_ATTENTION_BF16_OPERATION_ID
                    }
                },
                vec![q, k, v, pk, pv],
                &[rows, WIDTH],
                vec![
                    ("groups", uint(u64::from(grid.frames))),
                    ("head_dim", uint(HEAD_DIM)),
                    ("scale", SemanticValue::Rational(scale)),
                ],
            );
        }
        let mut result = None;
        for j in 0..u64::from(grid.frames) {
            let prefix = format!("frame.{j}");
            let query = self.gather(&format!("{prefix}.q"), q.clone(), j * hw, hw, 1, WIDTH)?;
            let (key, value, count) = if j == 0 {
                (k.clone(), v.clone(), rows)
            } else {
                let a = self.gather(
                    &format!("{prefix}.pose_k"),
                    pk.clone(),
                    (j - 1) * hw,
                    hw,
                    1,
                    WIDTH,
                )?;
                let b = self.gather(
                    &format!("{prefix}.pose_v"),
                    pv.clone(),
                    (j - 1) * hw,
                    hw,
                    1,
                    WIDTH,
                )?;
                (
                    self.concat(&format!("{prefix}.k"), k.clone(), a, rows + hw)?,
                    self.concat(&format!("{prefix}.v"), v.clone(), b, rows + hw)?,
                    rows + hw,
                )
            };
            let frame =
                self.attention(&format!("{prefix}.attention"), query, key, value, hw, count)?;
            result = Some(match result {
                None => frame,
                Some(prev) => {
                    self.concat(&format!("{prefix}.output"), prev, frame, (j + 1) * hw)?
                }
            });
        }
        result.ok_or_else(|| invalid("empty generation grid"))
    }
    /// The first generation block splits contiguous image and text rows. Later blocks
    /// publish the same existing gathers from two independently owned Request ports.
    pub(super) fn context_rows(
        &mut self,
        config: &Configuration,
        lengths: ContextLengths,
    ) -> Result<[Id; 2], VNextError> {
        let image_rows = u64::from(lengths.image);
        let text_rows = u64::from(lengths.text);
        let (image, text, text_start) = if config.reads_context_state() {
            let image = self.input(IMAGE_CONTEXT_STATE, &[image_rows, WIDTH], ElementType::Bf16)?;
            let text = self.input(TEXT_CONTEXT_STATE, &[text_rows, WIDTH], ElementType::Bf16)?;
            // The last block has no downstream context consumer.
            if !config.forwards_context() {
                return Ok([image, text]);
            }
            (image, text, 0)
        } else {
            let context =
                self.input(CONTEXT, &[image_rows + text_rows, WIDTH], ElementType::Bf16)?;
            (context.clone(), context, image_rows)
        };
        Ok([
            self.gather("image_context", image, 0, image_rows, 1, WIDTH)?,
            self.gather("text_context", text, text_start, text_rows, 1, WIDTH)?,
        ])
    }

    pub(super) fn cross(
        &mut self,
        x: Id,
        [img, text]: [Id; 2],
        lengths: ContextLengths,
        rows: u64,
    ) -> Result<Id, VNextError> {
        let ni = u64::from(lengths.image);
        let nt = u64::from(lengths.text);
        let gamma = self.weight("norm3.weight", &[WIDTH], ElementType::Bf16)?;
        let beta = self.weight("norm3.bias", &[WIDTH], ElementType::Bf16)?;
        let norm = self.emit(
            "cross_input",
            AFFINE_LAYER_NORM_BF16_OPERATION_ID,
            vec![x.clone(), gamma, beta],
            &[rows, WIDTH],
            norm_attrs("hidden_size")?,
        )?;
        let q = self.w8("cross_raw_q", "cross_attn.q", &norm, rows, WIDTH, WIDTH)?;
        let q = self.norm_rms("cross_q", "cross_attn.norm_q", q, rows)?;
        let mut attends = Vec::new();
        for (tag, suffix, c, n, profile) in [
            ("image", "_img", img, ni, WanAttentionProfile::Bf16Sdpa),
            ("text", "", text, nt, self.attention_profile),
        ] {
            let k = self.w8(
                &format!("{tag}.raw_k"),
                &format!("cross_attn.k{suffix}"),
                &c,
                n,
                WIDTH,
                WIDTH,
            )?;
            let k = self.norm_rms(
                &format!("{tag}.k"),
                &format!("cross_attn.norm_k{suffix}"),
                k,
                n,
            )?;
            let v = self.w8(
                &format!("{tag}.v"),
                &format!("cross_attn.v{suffix}"),
                &c,
                n,
                WIDTH,
                WIDTH,
            )?;
            attends.push(self.attention_with(
                profile,
                &format!("{tag}.attention"),
                q.clone(),
                k,
                v,
                rows,
                n,
            )?);
        }
        let a = self.emit(
            "joint_cross",
            PLAIN_RESIDUAL_ADD_BF16_OPERATION_ID,
            attends,
            &[rows, WIDTH],
            vec![],
        )?;
        let a = self.w8("cross_out", "cross_attn.o", &a, rows, WIDTH, WIDTH)?;
        self.emit(
            "cross_residual",
            PLAIN_RESIDUAL_ADD_BF16_OPERATION_ID,
            vec![x, a],
            &[rows, WIDTH],
            vec![],
        )
    }
}
