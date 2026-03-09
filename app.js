// JSONL Comparison Tool
class JSONLComparisonTool {
    constructor() {
        this.file1Data = new Map();
        this.file2Data = new Map();
        this.file1Stats = null;
        this.file2Stats = null;
        
        // File inputs
        this.file1Input = document.getElementById('file1');
        this.file2Input = document.getElementById('file2');
        this.stats1Input = document.getElementById('stats1');
        this.stats2Input = document.getElementById('stats2');
        
        // Buttons
        this.loadButton = document.getElementById('loadFiles');
        this.clearButton = document.getElementById('clearFiles');
        
        // Display sections
        this.comparisonSection = document.getElementById('comparison-section');
        this.comparisonResults = document.getElementById('comparisonResults');
        this.totalSamples = document.getElementById('totalSamples');
        
        this.init();
    }
    
    init() {
        this.file1Input.addEventListener('change', () => this.handleFileSelect());
        this.file2Input.addEventListener('change', () => this.handleFileSelect());
        this.stats1Input?.addEventListener('change', () => this.handleFileSelect());
        this.stats2Input?.addEventListener('change', () => this.handleFileSelect());
        this.loadButton.addEventListener('click', () => this.loadFiles());
        this.clearButton.addEventListener('click', () => this.clearFiles());
    }
    
    handleFileSelect() {
        // Enable load button if at least both JSONL files are selected
        const hasJsonlFiles = this.file1Input.files.length > 0 && this.file2Input.files.length > 0;
        this.loadButton.disabled = !hasJsonlFiles;
    }
    
    async loadFiles() {
        this.file1Data.clear();
        this.file2Data.clear();
        this.file1Stats = null;
        this.file2Stats = null;
        this.comparisonResults.innerHTML = '<p>Loading files...</p>';
        
        try {
            // Load JSONL files
            await this.loadJsonlFile(this.file1Input.files[0], this.file1Data);
            await this.loadJsonlFile(this.file2Input.files[0], this.file2Data);
            
            // Load stats files if provided
            if (this.stats1Input?.files.length > 0) {
                this.file1Stats = await this.loadStatsFile(this.stats1Input.files[0]);
            }
            if (this.stats2Input?.files.length > 0) {
                this.file2Stats = await this.loadStatsFile(this.stats2Input.files[0]);
            }
            
            this.displayComparison();
            
        } catch (error) {
            console.error('Error loading files:', error);
            this.comparisonResults.innerHTML = `<p class="error">Error loading files: ${error.message}</p>`;
        }
    }
    
    async loadJsonlFile(file, dataMap) {
        const content = await file.text();
        const lines = content.trim().split('\n').filter(line => line.trim());
        
        lines.forEach((line, index) => {
            try {
                const data = JSON.parse(line);
                if (data.sample_id) {
                    dataMap.set(data.sample_id, data);
                }
            } catch (e) {
                console.error(`Error parsing line ${index + 1}:`, e);
            }
        });
    }
    
    async loadStatsFile(file) {
        const content = await file.text();
        return JSON.parse(content);
    }
    
    // Normalize stats from file to consistent format
    normalizeStats(stats) {
        if (!stats) return null;
        
        return {
            // Sample info
            sampleCount: stats.sample_count ?? stats.sampleCount ?? null,
            
            // WER metrics
            avgWer: stats.avg_wer ?? stats.avgWer ?? null,
            aggWer: stats.agg_wer ?? stats.aggWer ?? null,
            medianWer: stats.median_wer ?? stats.medianWer ?? null,
            minWer: stats.min_wer ?? stats.minWer ?? null,
            maxWer: stats.max_wer ?? stats.maxWer ?? null,
            
            // Word-level errors
            totalSub: stats.total_sub ?? stats.totalSub ?? null,
            totalIns: stats.total_ins ?? stats.totalIns ?? null,
            totalDel: stats.total_del ?? stats.totalDel ?? null,
            totalRefWords: stats.total_ref_words ?? stats.totalRefWords ?? null,
            
            // Named Entity stats
            neTotalEntities: stats.ne_total_entities ?? stats.neTotalEntities ?? null,
            neExactMatches: stats.ne_exact_matches ?? stats.neExactMatches ?? null,
            neExactMatchRate: stats.ne_exact_match_rate ?? stats.neExactMatchRate ?? null,
            
            // NE Word WER
            neAggWordWer: stats.ne_agg_word_wer ?? stats.neAggWordWer ?? null,
            neAvgWordWer: stats.ne_avg_word_wer ?? stats.neAvgWordWer ?? null,
            neWordIns: stats.ne_word_ins ?? stats.neWordIns ?? null,
            neWordDel: stats.ne_word_del ?? stats.neWordDel ?? null,
            neWordSub: stats.ne_word_sub ?? stats.neWordSub ?? null,
            neRefWords: stats.ne_ref_words ?? stats.neRefWords ?? null,
            
            // NE Character Error
            neAggCharEr: stats.ne_agg_char_er ?? stats.neAggCharEr ?? null,
            neAvgCharEr: stats.ne_avg_char_er ?? stats.neAvgCharEr ?? null,
            neCharIns: stats.ne_char_ins ?? stats.neCharIns ?? null,
            neCharDel: stats.ne_char_del ?? stats.neCharDel ?? null,
            neCharSub: stats.ne_char_sub ?? stats.neCharSub ?? null,
            neRefChars: stats.ne_ref_chars ?? stats.neRefChars ?? null
        };
    }
    
    // Extract metrics from individual sample data
    extractMetrics(data) {
        if (!data) return null;
        
        return {
            wer: data.wer ?? data.wer_measure?.wer ?? null,
            mer: data.wer_measure?.mer ?? null,
            wil: data.wer_measure?.wil ?? null,
            wip: data.wer_measure?.wip ?? null,
            hits: data.wer_measure?.hits ?? null,
            substitutions: data.wer_measure?.substitutions ?? null,
            deletions: data.wer_measure?.deletions ?? null,
            insertions: data.wer_measure?.insertions ?? null,
            
            neWordWer: data.ne_wer?.word_wer ?? null,
            neWordIns: data.ne_wer?.word_ins ?? null,
            neWordDel: data.ne_wer?.word_del ?? null,
            neWordSub: data.ne_wer?.word_sub ?? null,
            neWordHits: data.ne_wer?.word_hits ?? null,
            neRefWords: data.ne_wer?.ref_words ?? null,
            
            neCharEr: data.ne_wer?.char_er ?? null,
            neCharIns: data.ne_wer?.char_ins ?? null,
            neCharDel: data.ne_wer?.char_del ?? null,
            neCharSub: data.ne_wer?.char_sub ?? null,
            neRefChars: data.ne_wer?.ref_chars ?? null,
            
            exactMatch: data.ne_wer?.exact_match ?? null,
            matchedSpan: data.ne_wer?.matched_span ?? null,
            
            namedEntity: data.named_entity ?? null,
            languageCode: data.language_code ?? null,
            audioPath: data.audio_path ?? null,
            audioDuration: data.audio_duration_ms ?? null,
            groundTruth: data.ground_truth ?? null,
            predicted: data.predicted ?? null
        };
    }
    
    displayComparison() {
        const allSampleIds = new Set([
            ...this.file1Data.keys(),
            ...this.file2Data.keys()
        ]);
        
        if (allSampleIds.size === 0) {
            this.comparisonResults.innerHTML = '<p>No valid data found in files.</p>';
            this.totalSamples.textContent = 'Total samples: 0';
            return;
        }
        
        this.totalSamples.textContent = `Total samples: ${allSampleIds.size}`;
        
        // Normalize stats from files
        const stats1 = this.normalizeStats(this.file1Stats);
        const stats2 = this.normalizeStats(this.file2Stats);
        
        // Build HTML
        let html = '';
        
        // Show stats comparison if stats files were loaded
        if (stats1 || stats2) {
            html += this.buildStatsFromFilesHTML(stats1, stats2);
        } else {
            html += '<div class="info-banner">💡 Tip: Upload stats JSON files for detailed statistics comparison.</div>';
        }
        
        // Build sample details table
        html += this.buildTableHTML(allSampleIds);
        
        this.comparisonResults.innerHTML = html;
        this.comparisonSection.classList.remove('hidden');
        
        // Initialize search and filter
        this.initializeTableControls();
    }
    
    buildStatsFromFilesHTML(stats1, stats2) {
        return `
            <div class="stats-container">
                <h3>📊 Statistics Comparison</h3>
                <div class="stats-grid">
                    ${this.buildStatsCard('File 1 (Reference)', stats1, 'file1-card')}
                    ${this.buildStatsCard('File 2 (Comparison)', stats2, 'file2-card')}
                </div>
            </div>
        `;
    }
    
    buildStatsCard(title, stats, cardClass) {
        if (!stats) {
            return `
                <div class="stats-card ${cardClass}">
                    <h4>📁 ${title}</h4>
                    <p class="no-stats">No stats file loaded</p>
                </div>
            `;
        }
        
        return `
            <div class="stats-card ${cardClass}">
                <h4>📁 ${title}</h4>
                <p class="sample-count">Samples: ${stats.sampleCount ?? 'N/A'}</p>
                
                <div class="stats-section">
                    <h5>WER Metrics</h5>
                    <table class="stats-table">
                        <thead>
                            <tr>
                                <th>Metric</th>
                                <th>Value</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>Average WER</td>
                                <td class="avg-value">${stats.avgWer}</td>
                            </tr>
                            <tr>
                                <td>Aggregate WER</td>
                                <td>${stats.aggWer}</td>
                            </tr>
                            <tr>
                                <td>Median WER</td>
                                <td>${stats.medianWer}</td>
                            </tr>
                            <tr>
                                <td>Min / Max WER</td>
                                <td>${stats.minWer} / ${stats.maxWer}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                
                
                <div class="stats-section">
                    <h5>Named Entity Recognition</h5>
                    <table class="stats-table">
                        <tbody>
                            <tr>
                                <td>Total Entities</td>
                                <td>${stats.neTotalEntities ?? 'N/A'}</td>
                            </tr>
                            <tr>
                                <td>Exact Matches</td>
                                <td>${stats.neExactMatches ?? 'N/A'}</td>
                            </tr>
                            <tr>
                                <td>Exact Match Rate</td>
                                <td class="avg-value">${this.formatPercent(stats.neExactMatchRate)}</td>
                            </tr>
                            <tr>
                                <td>Avg Word WER</td>
                                <td class="avg-value">${stats.neAvgWordWer}</td>
                            </tr>
                            <tr>
                                <td>Agg Word WER</td>
                                <td>${stats.neAggWordWer}</td>
                            </tr>
                                <tr>
                                <td>Avg Char Error</td>
                                <td class="avg-value">${stats.neAvgCharEr}</td>
                            </tr>
                            <tr>
                                <td>Agg Char Error</td>
                                <td>${stats.neAggCharEr}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                

                
                
            </div>
        `;
    }
    
    buildDeltaCard(stats1, stats2) {
        if (!stats1 || !stats2) {
            return `
                <div class="stats-card delta-card">
                    <h4>📈 Difference</h4>
                    <p class="no-stats">Need both stats files to compare</p>
                </div>
            `;
        }
        
        return `
            <div class="stats-card delta-card">
                <h4>📈 Difference (File2 - File1)</h4>
                <p class="sample-count">Lower is better ↓ (except Exact Match Rate)</p>
                
                <div class="stats-section">
                    <h5>WER Metrics</h5>
                    <table class="stats-table">
                        <thead>
                            <tr>
                                <th>Metric</th>
                                <th>Δ Value</th>
                                <th>Status</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${this.createDeltaRow('Avg WER', stats1.avgWer, stats2.avgWer)}
                            ${this.createDeltaRow('Agg WER', stats1.aggWer, stats2.aggWer)}
                            ${this.createDeltaRow('Median WER', stats1.medianWer, stats2.medianWer)}
                        </tbody>
                    </table>
                </div>
                
                <div class="stats-section">
                    <h5>Word-Level Errors</h5>
                    <table class="stats-table">
                        <tbody>
                            ${this.createDeltaRow('Substitutions', stats1.totalSub, stats2.totalSub, false, true)}
                            ${this.createDeltaRow('Insertions', stats1.totalIns, stats2.totalIns, false, true)}
                            ${this.createDeltaRow('Deletions', stats1.totalDel, stats2.totalDel, false, true)}
                        </tbody>
                    </table>
                </div>
                
                <div class="stats-section">
                    <h5>Named Entity Metrics</h5>
                    <table class="stats-table">
                        <tbody>
                            ${this.createDeltaRow('Exact Match Rate', stats1.neExactMatchRate, stats2.neExactMatchRate, true)}
                            ${this.createDeltaRow('Avg NE Word WER', stats1.neAvgWordWer, stats2.neAvgWordWer)}
                            ${this.createDeltaRow('Agg NE Word WER', stats1.neAggWordWer, stats2.neAggWordWer)}
                            ${this.createDeltaRow('Avg NE Char Err', stats1.neAvgCharEr, stats2.neAvgCharEr)}
                            ${this.createDeltaRow('Agg NE Char Err', stats1.neAggCharEr, stats2.neAggCharEr)}
                        </tbody>
                    </table>
                </div>
                
                <div class="stats-section">
                    <h5>NE Error Counts</h5>
                    <table class="stats-table">
                        <tbody>
                            ${this.createDeltaRow('NE Word Sub', stats1.neWordSub, stats2.neWordSub, false, true)}
                            ${this.createDeltaRow('NE Word Ins', stats1.neWordIns, stats2.neWordIns, false, true)}
                            ${this.createDeltaRow('NE Word Del', stats1.neWordDel, stats2.neWordDel, false, true)}
                            ${this.createDeltaRow('NE Char Sub', stats1.neCharSub, stats2.neCharSub, false, true)}
                            ${this.createDeltaRow('NE Char Ins', stats1.neCharIns, stats2.neCharIns, false, true)}
                            ${this.createDeltaRow('NE Char Del', stats1.neCharDel, stats2.neCharDel, false, true)}
                        </tbody>
                    </table>
                </div>
            </div>
        `;
    }
    
    createDeltaRow(metricName, val1, val2, higherIsBetter = false, isCount = false) {
        if (val1 === null || val1 === undefined || val2 === null || val2 === undefined) {
            return `
                <tr>
                    <td>${metricName}</td>
                    <td>N/A</td>
                    <td><span class="status-neutral">—</span></td>
                </tr>
            `;
        }
        
        const delta = val2 - val1;
        const displayDelta = isCount ? delta : delta.toFixed(4);
        
        let statusClass, statusIcon;
        const threshold = isCount ? 0 : 0.0001;
        
        if (higherIsBetter) {
            if (delta > threshold) {
                statusClass = 'status-better';
                statusIcon = '✅ Better';
            } else if (delta < -threshold) {
                statusClass = 'status-worse';
                statusIcon = '❌ Worse';
            } else {
                statusClass = 'status-neutral';
                statusIcon = '➖ Same';
            }
        } else {
            if (delta < -threshold) {
                statusClass = 'status-better';
                statusIcon = '✅ Better';
            } else if (delta > threshold) {
                statusClass = 'status-worse';
                statusIcon = '❌ Worse';
            } else {
                statusClass = 'status-neutral';
                statusIcon = '➖ Same';
            }
        }
        
        const sign = delta > 0 ? '+' : '';
        
        return `
            <tr>
                <td>${metricName}</td>
                <td class="${statusClass}">${sign}${displayDelta}</td>
                <td><span class="${statusClass}">${statusIcon}</span></td>
            </tr>
        `;
    }
    
    buildTableHTML(allSampleIds) {
        const sortedSampleIds = Array.from(allSampleIds).sort();
        
        let html = `
            <h3>📋 Sample Details</h3>
            <div class="table-controls">
                <input type="text" id="searchInput" placeholder="🔍 Search samples..." class="search-input">
                <select id="filterExactMatch" class="filter-select">
                    <option value="all">All Samples</option>
                    <option value="exact">✅ Exact Match Only</option>
                    <option value="mismatch">❌ Mismatch Only</option>
                </select>
                <span class="results-count" id="resultsCount">${sortedSampleIds.length} samples</span>
            </div>
            <div class="table-wrapper">
            <table class="comparison-table" id="comparisonTable">
                <thead>
                    <tr>
                        <th>Sample ID</th>
                        <th>Named Entity</th>
                        <th>Ground Truth</th>
                        <th>Transcription</th>
                        <th>WER</th>
                        <th>NE Word WER</th>
                        <th>NE Char Err</th>
                        <th>Exact Match</th>
                        <th>Details</th>
                    </tr>
                </thead>
                <tbody>
        `;
        
        sortedSampleIds.forEach(sampleId => {
            const data1 = this.file1Data.get(sampleId);
            const data2 = this.file2Data.get(sampleId);
            
            const m1 = this.extractMetrics(data1);
            const m2 = this.extractMetrics(data2);
            
            const wer1 = m1 ? this.formatValue(m1.wer) : 'N/A';
            const wer2 = m2 ? this.formatValue(m2.wer) : 'N/A';
            
            const neWordWer1 = m1 ? this.formatValue(m1.neWordWer) : 'N/A';
            const neWordWer2 = m2 ? this.formatValue(m2.neWordWer) : 'N/A';
            
            const neCharEr1 = m1 ? this.formatValue(m1.neCharEr) : 'N/A';
            const neCharEr2 = m2 ? this.formatValue(m2.neCharEr) : 'N/A';
            
            const exactMatch1 = m1?.exactMatch;
            const exactMatch2 = m2?.exactMatch;
            
            const groundTruth1 = m1 ? this.escapeHtml(m1.groundTruth || '') : '';
            const groundTruth2 = m2 ? this.escapeHtml(m2.groundTruth || '') : '';
            
            const predicted1 = m1 ? this.escapeHtml(m1.predicted || '') : '';
            const predicted2 = m2 ? this.escapeHtml(m2.predicted || '') : '';
            
            const namedEntity1 = m1 ? this.escapeHtml(m1.namedEntity || '') : '';
            const namedEntity2 = m2 ? this.escapeHtml(m2.namedEntity || '') : '';
            
            const matchedSpan1 = m1 ? this.escapeHtml(m1.matchedSpan || '') : '';
            const matchedSpan2 = m2 ? this.escapeHtml(m2.matchedSpan || '') : '';
            
            const audioPath = m1?.audioPath || m2?.audioPath || '';
            
            const hasExactMatch = exactMatch1 === true || exactMatch2 === true;
            const hasMismatch = exactMatch1 === false || exactMatch2 === false;
            const rowClass = hasExactMatch && !hasMismatch ? 'exact-match-row' : hasMismatch ? 'mismatch-row' : '';
            
            html += `
                <tr class="${rowClass}" data-exact-match="${hasExactMatch}" data-mismatch="${hasMismatch}">
                    <td class="sample-id">
                        <span class="sample-id-text">${this.escapeHtml(sampleId)}</span>
                        ${audioPath ? `<button class="play-audio-btn" title="Play Audio" data-audio-path="${this.escapeHtml(audioPath)}"></button>` : ''}
                    </td>
                    <td class="named-entity-cell">
                        <div class="ne-info">
                            <span class="ne-label">Entity:</span> ${this.combineValues(namedEntity1, namedEntity2)}
                        </div>
                        <div class="ne-info">
                            <span class="ne-label">Matched:</span> ${this.combineValues(matchedSpan1, matchedSpan2)}
                        </div>
                    </td>
                    <td class="wrap-text">${this.createAccordion('gt', 'Ground Truth', groundTruth1, groundTruth2)}</td>
                    <td class="wrap-text">${this.createAccordion('pred', 'Predicted', predicted1, predicted2)}</td>
                    <td class="metric-cell">${this.createMetricComparison(wer1, wer2)}</td>
                    <td class="metric-cell">${this.createMetricComparison(neWordWer1, neWordWer2)}</td>
                    <td class="metric-cell">${this.createMetricComparison(neCharEr1, neCharEr2)}</td>
                    <td class="metric-cell">${this.createExactMatchDisplay(exactMatch1, exactMatch2)}</td>
                    <td class="details-cell">${this.createDetailsButton(data1, data2, sampleId)}</td>
                </tr>
            `;
        });
        
        html += '</tbody></table></div>';
        return html;
    }
    
    initializeTableControls() {
        const searchInput = document.getElementById('searchInput');
        const filterSelect = document.getElementById('filterExactMatch');
        const resultsCount = document.getElementById('resultsCount');
        
        const updateResultsCount = () => {
            const visibleRows = document.querySelectorAll('#comparisonTable tbody tr:not([style*="display: none"])');
            resultsCount.textContent = `${visibleRows.length} samples`;
        };
        
        searchInput?.addEventListener('input', (e) => {
            const searchTerm = e.target.value.toLowerCase();
            const rows = document.querySelectorAll('#comparisonTable tbody tr');
            rows.forEach(row => {
                const text = row.textContent.toLowerCase();
                const matchesSearch = text.includes(searchTerm);
                const currentDisplay = row.style.display;
                
                // Check filter state
                const filter = filterSelect.value;
                const isExact = row.dataset.exactMatch === 'true';
                const isMismatch = row.dataset.mismatch === 'true';
                
                let matchesFilter = true;
                if (filter === 'exact') matchesFilter = isExact && !isMismatch;
                if (filter === 'mismatch') matchesFilter = isMismatch;
                
                row.style.display = (matchesSearch && matchesFilter) ? '' : 'none';
            });
            updateResultsCount();
        });
        
        filterSelect?.addEventListener('change', (e) => {
            const filter = e.target.value;
            const searchTerm = searchInput.value.toLowerCase();
            const rows = document.querySelectorAll('#comparisonTable tbody tr');
            
            rows.forEach(row => {
                const isExact = row.dataset.exactMatch === 'true';
                const isMismatch = row.dataset.mismatch === 'true';
                const text = row.textContent.toLowerCase();
                const matchesSearch = !searchTerm || text.includes(searchTerm);
                
                let matchesFilter = true;
                if (filter === 'exact') matchesFilter = isExact && !isMismatch;
                if (filter === 'mismatch') matchesFilter = isMismatch;
                
                row.style.display = (matchesSearch && matchesFilter) ? '' : 'none';
            });
            updateResultsCount();
        });
    }
    
    createMetricComparison(val1, val2) {
        const v1 = parseFloat(val1);
        const v2 = parseFloat(val2);
        
        let class1 = '', class2 = '';
        
        if (!isNaN(v1) && !isNaN(v2)) {
            if (v1 < v2) {
                class1 = 'better-value';
                class2 = 'worse-value';
            } else if (v2 < v1) {
                class1 = 'worse-value';
                class2 = 'better-value';
            } else {
                class1 = 'same-value';
                class2 = 'same-value';
            }
        }
        
        return `
            <div class="metric-comparison">
                <span class="file1-metric ${class1}" title="File 1">${val1}</span>
                <span class="metric-separator">/</span>
                <span class="file2-metric ${class2}" title="File 2">${val2}</span>
            </div>
        `;
    }
    
    createExactMatchDisplay(match1, match2) {
        const icon1 = match1 === true ? '✅' : match1 === false ? '❌' : '—';
        const icon2 = match2 === true ? '✅' : match2 === false ? '❌' : '—';
        
        return `
            <div class="exact-match-display">
                <span class="file1-metric" title="File 1">${icon1}</span>
                <span class="metric-separator">/</span>
                <span class="file2-metric" title="File 2">${icon2}</span>
            </div>
        `;
    }
    
    createDetailsButton(data1, data2, sampleId) {
        const detailsId = `details-${sampleId.replace(/[^a-zA-Z0-9]/g, '_')}`;
        
        return `
            <button class="details-btn" onclick="toggleDetails('${detailsId}')">📋</button>
            <div id="${detailsId}" class="details-panel hidden">
                <div class="details-header">
                    <h4>Sample: ${this.escapeHtml(sampleId)}</h4>
                    <button class="close-btn" onclick="toggleDetails('${detailsId}')">✕</button>
                </div>
                <div class="details-content">
                    <div class="details-column">
                        <h5>File 1</h5>
                        ${data1 ? this.formatDetailsPanel(data1) : '<p>No data</p>'}
                    </div>
                    <div class="details-column">
                        <h5>File 2</h5>
                        ${data2 ? this.formatDetailsPanel(data2) : '<p>No data</p>'}
                    </div>
                </div>
            </div>
        `;
    }
    
    formatDetailsPanel(data) {
        const m = this.extractMetrics(data);
        if (!m) return '<p>No metrics</p>';
        
        return `
            <table class="details-table">
                <tr><td>Language</td><td>${m.languageCode || 'N/A'}</td></tr>
                <tr><td>Audio Duration</td><td>${m.audioDuration ? (m.audioDuration / 1000).toFixed(2) + 's' : 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>WER Metrics</strong></td></tr>
                <tr><td>WER</td><td>${this.formatValue(m.wer)}</td></tr>
                <tr><td>MER</td><td>${this.formatValue(m.mer)}</td></tr>
                <tr><td>WIL</td><td>${this.formatValue(m.wil)}</td></tr>
                <tr><td>WIP</td><td>${this.formatValue(m.wip)}</td></tr>
                <tr><td>Hits / Sub / Del / Ins</td><td>${m.hits ?? 'N/A'} / ${m.substitutions ?? 'N/A'} / ${m.deletions ?? 'N/A'} / ${m.insertions ?? 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>NE Word Metrics</strong></td></tr>
                <tr><td>NE Word WER</td><td>${this.formatValue(m.neWordWer)}</td></tr>
                <tr><td>Hits / Sub / Del / Ins</td><td>${m.neWordHits ?? 'N/A'} / ${m.neWordSub ?? 'N/A'} / ${m.neWordDel ?? 'N/A'} / ${m.neWordIns ?? 'N/A'}</td></tr>
                <tr><td>Ref Words</td><td>${m.neRefWords ?? 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>NE Char Metrics</strong></td></tr>
                <tr><td>NE Char Error</td><td>${this.formatValue(m.neCharEr)}</td></tr>
                <tr><td>Sub / Del / Ins</td><td>${m.neCharSub ?? 'N/A'} / ${m.neCharDel ?? 'N/A'} / ${m.neCharIns ?? 'N/A'}</td></tr>
                <tr><td>Ref Chars</td><td>${m.neRefChars ?? 'N/A'}</td></tr>
                <tr class="section-header"><td colspan="2"><strong>Match Info</strong></td></tr>
                <tr><td>Exact Match</td><td>${m.exactMatch === true ? '✅ Yes' : m.exactMatch === false ? '❌ No' : 'N/A'}</td></tr>
                <tr><td>Matched Span</td><td>${m.matchedSpan || 'N/A'}</td></tr>
            </table>
        `;
    }
    
    createAccordion(id, label, val1, val2) {
        const combined = this.combineValues(val1, val2);
        return `
            <details class="accordion">
                <summary>${label}</summary>
                <div class="accordion-content">${combined}</div>
            </details>
        `;
    }
    
    combineValues(val1, val2) {
        if (!val1 && !val2) return '<span class="na-value">N/A</span>';
        if (!val1) return `<div class="file-value file2"><span class="file-tag">F2:</span> ${val2}</div>`;
        if (!val2) return `<div class="file-value file1"><span class="file-tag">F1:</span> ${val1}</div>`;
        if (val1 === val2) return `<span class="same-value-text">${val1}</span>`;
        return `
            <div class="file-value file1"><span class="file-tag">F1:</span> ${val1}</div>
            <div class="file-value file2"><span class="file-tag">F2:</span> ${val2}</div>
        `;
    }
    
    formatValue(value) {
        if (value === undefined || value === null) return 'N/A';
        if (typeof value === 'number') {
            return value.toFixed(4);
        }
        return String(value);
    }
    
    formatPercent(value) {
        if (value === undefined || value === null) return 'N/A';
        if (typeof value === 'number') {
            return (value * 100).toFixed(2) + '%';
        }
        return String(value);
    }
    
    escapeHtml(text) {
        if (!text) return '';
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
    
    clearFiles() {
        this.file1Input.value = '';
        this.file2Input.value = '';
        if (this.stats1Input) this.stats1Input.value = '';
        if (this.stats2Input) this.stats2Input.value = '';
        this.file1Data.clear();
        this.file2Data.clear();
        this.file1Stats = null;
        this.file2Stats = null;
        this.comparisonResults.innerHTML = '';
        this.totalSamples.textContent = 'Total samples: 0';
        this.comparisonSection.classList.add('hidden');
        this.loadButton.disabled = true;
        this.stopAudio();
    }
    
    stopAudio() {
        if (this.currentAudio) {
            this.currentAudio.pause();
            this.currentAudio = null;
        }
        const playingBtns = document.querySelectorAll('.play-audio-btn.playing');
        playingBtns.forEach(btn => btn.classList.remove('playing'));
    }
}

// Global function for toggling details
function toggleDetails(id) {
    const panel = document.getElementById(id);
    if (panel) {
        panel.classList.toggle('hidden');
    }
}

// Initialize the app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    const app = new JSONLComparisonTool();
    
    document.addEventListener('click', (e) => {
        const btn = e.target.closest('.play-audio-btn');
        if (btn) {
            e.preventDefault();
            e.stopPropagation();
            
            app.stopAudio();
            
            const audioPath = btn.getAttribute('data-audio-path');
            if (audioPath) {
                const audio = new Audio(audioPath);
                app.currentAudio = audio;
                
                audio.play().catch(error => {
                    console.error('Error playing audio:', error);
                });
                
                btn.classList.add('playing');
                audio.onended = () => btn.classList.remove('playing');
                audio.onerror = () => btn.classList.remove('playing');
            }
        }
    });
});