-- ============================================================
-- top-ai 硬编码内容入库脚本
-- 生成时间: 2026-04-09
-- ============================================================
--
-- ┌─────────────────────────────────────────────────────────┐
-- │              平台管理 vs 租户管理 职责分层                │
-- ├──────────────────────┬──────────────────────────────────┤
-- │  平台管理端           │  租户管理端                       │
-- │  (platform_admin)    │  (tenant_admin)                  │
-- ├──────────────────────┼──────────────────────────────────┤
-- │ • 定义 Agent 目录     │ • 从目录中勾选启用的 Agent        │
-- │ • 定义 Skill 目录     │ • 从目录中勾选启用的技能           │
-- │ • 管理模型池           │ • 创建租户私有自定义技能           │
-- │ • 管理行业配置         │ • 覆盖 Agent 个性化配置           │
-- │ • 管理全局路由默认值   │ • 覆盖部分系统参数                │
-- │ • 创建/管理租户        │ • 管理本租户用户                  │
-- │ • 平台级监控           │ • 查看本租户对话和用量             │
-- └──────────────────────┴──────────────────────────────────┘
--
-- 多租户覆盖读取规则（tenant_id=NULL 为平台默认）：
--   优先取 tenant_id=当前租户 的行，不存在则 fallback 到 tenant_id=NULL
--   SQL 模式:
--     SELECT ... ORDER BY (tenant_id IS NULL) ASC LIMIT 1
--     或使用 COALESCE(租户值, 全局值)
-- ============================================================

SET NAMES utf8mb4;
SET FOREIGN_KEY_CHECKS = 0;


-- ============================================================
-- 1. 系统配置表
--    • 平台管理端维护 tenant_id=NULL 的全局默认值
--    • 租户管理端可覆盖部分参数（RPA地址、Java API地址等）
--    • 纯平台参数（API_SECRET_KEY、API_PORT等）不允许租户覆盖
--      → 建议在应用层白名单控制可覆盖的 config_key
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_config` (
  `id`              INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`       VARCHAR(50)           DEFAULT NULL
                    COMMENT 'NULL=平台全局默认(平台管理端维护); 有值=租户覆盖(租户管理端维护)',
  `config_key`      VARCHAR(100) NOT NULL COMMENT '配置键',
  `config_value`    TEXT         NOT NULL COMMENT '配置值',
  `config_group`    VARCHAR(50)  NOT NULL DEFAULT 'general'
                    COMMENT '分组: general/model/rag/rpa/system',
  `tenant_override` TINYINT(1)   NOT NULL DEFAULT 0
                    COMMENT '1=允许租户覆盖此项; 0=仅平台管理端可修改',
  `description`     VARCHAR(255)          COMMENT '说明',
  `is_secret`       TINYINT(1)   NOT NULL DEFAULT 0
                    COMMENT '是否敏感（前端脱敏展示）',
  `updated_at`      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP
                    ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_key` (`tenant_id`, `config_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='系统配置（平台全局默认+租户可选覆盖，tenant_id=NULL为平台默认）';

-- 平台全局默认配置（由平台管理端维护）
INSERT INTO `sys_config`
  (`tenant_id`,`config_key`,`config_value`,`config_group`,`tenant_override`,`description`,`is_secret`)
VALUES
-- 模型配置（仅平台管理端可改）
(NULL,'MINIMAX_API_BASE',       'https://api.minimax.chat/v1',                              'model',0,'MiniMax API地址',0),
(NULL,'MINIMAX_MODEL',          'MiniMax-M2.7',                                             'model',0,'MiniMax 默认模型',0),
(NULL,'QWEN_API_BASE',          'https://dashscope.aliyuncs.com/compatible-mode/v1',        'model',0,'通义千问 API地址',0),
(NULL,'QWEN_MODEL',             'qwen-plus',                                                'model',0,'通义千问 默认模型',0),
(NULL,'QWEN_EMBEDDING_MODEL',   'text-embedding-v3',                                        'model',0,'通义千问 Embedding模型',0),
(NULL,'LOCAL_MODEL_API_BASE',   'http://localhost:11434/v1',                                'model',0,'本地模型 API地址(Ollama)',0),
(NULL,'LOCAL_MODEL_NAME',       'qwen2.5:7b',                                               'model',0,'本地模型名称',0),
(NULL,'CIRCUIT_BREAKER_THRESHOLD',    '5',                                                  'model',0,'熔断连续失败阈值',0),
(NULL,'CIRCUIT_BREAKER_RESET_SECONDS','120',                                                'model',0,'熔断恢复等待秒数',0),
-- RAG配置（仅平台管理端可改）
(NULL,'CHROMA_PERSIST_DIR',     './data/chroma_db',                                         'rag',  0,'ChromaDB持久化目录',0),
(NULL,'RAG_CHUNK_SIZE',         '500',                                                      'rag',  0,'文档分块大小(字符数)',0),
(NULL,'RAG_CHUNK_OVERLAP',      '50',                                                       'rag',  0,'分块重叠字符数',0),
(NULL,'RAG_SCORE_THRESHOLD',    '0.3',                                                      'rag',  0,'向量相似度阈值',0),
(NULL,'RAG_TOP_K_DEFAULT',      '5',                                                        'rag',  0,'默认检索条数',0),
(NULL,'RAG_TOP_K_AGENT',        '3',                                                        'rag',  0,'Agent注入检索条数',0),
(NULL,'RAG_AGENT_TOP_K_PER_CAT','2',                                                        'rag',  0,'Agent每类别检索条数',0),
(NULL,'RAG_TIMEOUT_SECONDS',    '5.0',                                                      'rag',  0,'RAG检索超时秒数',0),
-- RPA配置（租户可覆盖：每家公司RPA部署地址不同）
(NULL,'RPA_ENGINE',             'yingdao',                                                  'rpa',  1,'RPA引擎: yingdao/aisaiq/uipath',0),
(NULL,'RPA_API_BASE',           'http://localhost:8090/api',                                'rpa',  1,'RPA服务端API地址',0),
(NULL,'RPA_CLIENT_API',         'http://localhost:8091',                                    'rpa',  1,'RPA客户端API地址',0),
(NULL,'RPA_REQUEST_TIMEOUT',    '300',                                                      'rpa',  1,'RPA请求超时秒数',0),
(NULL,'RPA_MAX_RETRIES',        '3',                                                        'rpa',  1,'RPA最大重试次数',0),
-- Java业务中台（租户可覆盖：每家公司部署不同服务器）
(NULL,'JAVA_API_BASE',          'http://localhost:9090/api',                                'system',1,'Java后端API地址',0),
-- 纯平台系统参数（不允许租户覆盖）
(NULL,'API_HOST',               '0.0.0.0',                                                  'system',0,'API监听地址',0),
(NULL,'API_PORT',               '8001',                                                     'system',0,'API监听端口',0),
(NULL,'API_SECRET_KEY',         'pharma-ai-secret-CHANGE-ME-IN-PRODUCTION',                 'system',0,'JWT签名密钥(生产必须修改)',1),
(NULL,'TOKEN_EXPIRE_SECONDS',   '86400',                                                    'system',0,'JWT Token有效期(秒)',0),
(NULL,'SESSION_TTL_SECONDS',    '7200',                                                     'system',0,'会话最大空闲时间(秒)',0),
(NULL,'MEMORY_MAX_TURNS',       '20',                                                       'system',0,'单会话最大对话轮次',0),
(NULL,'MEMORY_COMPRESS_THRESHOLD','40',                                                     'system',0,'对话压缩触发阈值(条)',0),
(NULL,'MEMORY_COMPRESS_KEEP',   '10',                                                       'system',0,'压缩后保留最近消息条数',0),
(NULL,'MEMORY_SHARED_MAX',      '200',                                                      'system',0,'跨Agent共享池最大条目数',0),
(NULL,'AGENT_TIMEOUT',          '300',                                                      'system',0,'单Agent执行超时(秒)',0),
(NULL,'PARALLEL_TIMEOUT',       '120',                                                      'system',0,'并行Agent执行超时(秒)',0),
(NULL,'TOOL_CALL_TIMEOUT',      '10',                                                       'system',0,'工具调用超时(秒)',0),
(NULL,'LLM_CALL_TIMEOUT',       '60',                                                       'system',0,'LLM调用超时(秒)',0),
(NULL,'LOG_DIR',                './logs',                                                   'system',0,'日志目录',0),
(NULL,'LOG_RETENTION_DAYS',     '30',                                                       'system',0,'普通日志保留天数',0),
(NULL,'LOG_ERROR_RETENTION_DAYS','90',                                                      'system',0,'错误日志保留天数',0),
(NULL,'STREAM_CHUNK_SIZE',      '30',                                                       'system',0,'流式输出每块字符数',0),
(NULL,'SESSION_TITLE_MAX_LEN',  '20',                                                       'system',0,'会话标题截断长度',0)
ON DUPLICATE KEY UPDATE `config_value`=VALUES(`config_value`),
                        `tenant_override`=VALUES(`tenant_override`);


-- ============================================================
-- 2. 模型定义表（平台管理端维护，所有租户只读共用）
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_model` (
  `model_key`   VARCHAR(50)   NOT NULL COMMENT '模型标识: minimax/qwen/local',
  `label`       VARCHAR(100)  NOT NULL COMMENT '显示名称',
  `api_base`    VARCHAR(255)           COMMENT 'API地址',
  `model_name`  VARCHAR(100)  NOT NULL COMMENT '模型名称',
  `max_tokens`  INT           NOT NULL DEFAULT 2048,
  `temperature` DECIMAL(3,2)  NOT NULL DEFAULT 0.50,
  `lb_weight`   TINYINT       NOT NULL DEFAULT 1 COMMENT '负载均衡权重',
  `enabled`     TINYINT(1)    NOT NULL DEFAULT 1,
  `sort_order`  INT           NOT NULL DEFAULT 0,
  PRIMARY KEY (`model_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='可用模型定义（平台管理端维护，租户只读共用）';

INSERT INTO `sys_model` VALUES
('minimax','MiniMax-M2.7',       'https://api.minimax.chat/v1',                         'MiniMax-M2.7',4096,0.30,3,1,1),
('qwen',   '通义千问 Plus',       'https://dashscope.aliyuncs.com/compatible-mode/v1',   'qwen-plus',   2048,0.50,2,1,2),
('local',  '本地模型 (Ollama)',   'http://localhost:11434/v1',                           'qwen2.5:7b',  2048,0.30,1,1,3)
ON DUPLICATE KEY UPDATE `label`=VALUES(`label`), `model_name`=VALUES(`model_name`);


-- ============================================================
-- 3. 场景→模型路由表
--    • 平台管理端：维护 tenant_id=NULL 的全局默认路由
--    • 租户管理端：可添加/覆盖自己 tenant_id 的路由记录
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_scene_routing` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`   VARCHAR(50)           DEFAULT NULL
                COMMENT 'NULL=平台全局默认; 有值=租户专属覆盖',
  `scene`       VARCHAR(50)  NOT NULL COMMENT '场景标识',
  `model_key`   VARCHAR(50)  NOT NULL COMMENT '模型标识',
  `priority`    TINYINT      NOT NULL DEFAULT 1 COMMENT '优先级，越小越优先',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_scene_priority` (`tenant_id`,`scene`,`priority`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='场景到模型路由（平台全局默认+租户可覆盖）';

INSERT INTO `sys_scene_routing` (`tenant_id`,`scene`,`model_key`,`priority`) VALUES
(NULL,'complex_reasoning',  'minimax',1),(NULL,'complex_reasoning',  'qwen',   2),
(NULL,'simple_qa',          'qwen',   1),(NULL,'simple_qa',          'minimax',2),
(NULL,'privacy_sensitive',  'local',  1),(NULL,'privacy_sensitive',  'minimax',2),
(NULL,'document_analysis',  'minimax',1),(NULL,'document_analysis',  'qwen',   2),
(NULL,'diff_analysis',      'minimax',1),(NULL,'diff_analysis',      'qwen',   2),
(NULL,'agent_coordination', 'minimax',1),(NULL,'agent_coordination', 'qwen',   2),
(NULL,'compliance_check',   'minimax',1),(NULL,'compliance_check',   'qwen',   2),
(NULL,'risk_assessment',    'minimax',1),(NULL,'risk_assessment',    'qwen',   2),
(NULL,'tool_execution',     'qwen',   1),(NULL,'tool_execution',     'minimax',2),
(NULL,'sql_generation',     'minimax',1),(NULL,'sql_generation',     'local',  2),(NULL,'sql_generation','qwen',3)
ON DUPLICATE KEY UPDATE `model_key`=VALUES(`model_key`);


-- ============================================================
-- 4a. Agent 定义表（平台管理端独占维护）
--     • 平台管理端：增删改 Agent 定义，控制是否"上架"(enabled)
--     • 租户管理端：只读，从已上架Agent中勾选订阅（见 sys_tenant_agent）
--     • 对应现有 agent_config_routes.py AGENT_ICONS 硬编码
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_agent` (
  `agent_key`      VARCHAR(50)  NOT NULL COMMENT 'Agent唯一标识',
  `agent_name`     VARCHAR(50)  NOT NULL COMMENT 'Agent显示名称',
  `icon`           VARCHAR(20)  NOT NULL DEFAULT '🤖' COMMENT 'Agent图标',
  `color`          VARCHAR(20)  NOT NULL DEFAULT '#f0f0f0' COMMENT '卡片背景色',
  `description`    VARCHAR(255)          COMMENT 'Agent功能描述',
  `prompt_file`    VARCHAR(100)          COMMENT '提示词文件（相对 data/prompts/agents/）',
  `rag_categories` VARCHAR(200)          COMMENT 'RAG检索默认分类，逗号分隔',
  `default_model`  VARCHAR(50)           COMMENT '默认模型key（NULL=auto）',
  `enabled`        TINYINT(1)   NOT NULL DEFAULT 1
                   COMMENT '平台上架状态: 1=已上架可供租户订阅; 0=下架',
  `sort_order`     INT          NOT NULL DEFAULT 0,
  PRIMARY KEY (`agent_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='Agent目录（平台管理端维护，租户从此目录中订阅）';

INSERT INTO `sys_agent` VALUES
('purchase',      '采购Agent',     '🛒','#dbeafe','采购订单管理、供应商查询比价、补货建议',         'purchase_agent.md',      'supply_chain,drug_info',NULL,1,1),
('data_analysis', '数据分析Agent', '📊','#dbeafe','跨域综合经营分析、KPI看板、经营报表',            'data_analysis_agent.md', 'supply_chain,business', NULL,1,2),
('warehouse',     '仓储Agent',     '🏭','#ede9fe','库存盘点、效期管理、出入库操作',                 'inventory_agent.md',     'supply_chain,drug_info',NULL,1,3),
('quality',       '质管Agent',     '🔬','#fce7f3','药品质量检验、不合格品处理、召回管理',           NULL,                     'compliance,drug_info',  NULL,1,4),
('logistics',     '物流Agent',     '🚚','#fef3c7','物流配送跟踪、时效分析、异常处理',               'logistics_agent.md',     'supply_chain',          NULL,1,5),
('compliance',    '合规Agent',     '✅','#f0fdf4','GSP合规检查、资质管理、药品追溯',                'compliance_agent.md',    'compliance,drug_info',  'minimax',1,6),
('risk',          '风控Agent',     '⚠️','#fff7ed','价格风险、回款风险、供应商风险预警',             'risk_agent.md',          'business,supply_chain', NULL,1,7),
('document',      '文档Agent',     '📄','#f0f9ff','OCR识别、合同解析、GSP台账生成',                 NULL,                     'compliance,supply_chain',NULL,1,8),
('operation',     '操作Agent',     '⚙️','#f7f7f7','FSM流程引擎、RPA自动化操作执行',                'operation_agent.md',     'supply_chain',          NULL,1,9),
('sales',         '销售Agent',     '💰','#fef9c3','销售订单分析、客户管理、毛利分析',               'sales_agent.md',         'business,supply_chain', NULL,1,10),
('finance',       '财务Agent',     '💳','#fdf2f8','应收应付管理、发票核验、财务报表',               'finance_agent.md',       'business',              NULL,1,11)
ON DUPLICATE KEY UPDATE `agent_name`=VALUES(`agent_name`),
                        `description`=VALUES(`description`),
                        `enabled`=VALUES(`enabled`);


-- ============================================================
-- 4b. 租户 Agent 订阅配置表
--     • 租户管理端：从 sys_agent(enabled=1) 中勾选订阅
--     • 可覆盖：enabled / rag_categories / custom_prompt / default_model
--     • 未配置的字段 COALESCE fallback 到 sys_agent 全局默认值
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_tenant_agent` (
  `id`             INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`      VARCHAR(50)  NOT NULL COMMENT '租户ID',
  `agent_key`      VARCHAR(50)  NOT NULL COMMENT 'Agent标识，对应 sys_agent.agent_key',
  `subscribed`     TINYINT(1)   NOT NULL DEFAULT 1
                   COMMENT '租户是否订阅此Agent(1=已订阅/启用; 0=未订阅/禁用)',
  `rag_categories` VARCHAR(200)          COMMENT '覆盖RAG分类（NULL=使用sys_agent默认值）',
  `custom_prompt`  TEXT                  COMMENT '租户补充提示词（追加到全局提示词后，可描述本公司业务特点）',
  `default_model`  VARCHAR(50)           COMMENT '覆盖默认模型（NULL=使用sys_agent默认值）',
  `created_at`     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_agent` (`tenant_id`,`agent_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='租户Agent订阅配置（租户管理端维护，覆盖平台默认值）';

-- 默认租户（医药行业）订阅所有Agent
INSERT INTO `sys_tenant_agent` (`tenant_id`,`agent_key`,`subscribed`) VALUES
('default','purchase',     1),('default','data_analysis',1),('default','warehouse',    1),
('default','quality',      1),('default','logistics',    1),('default','compliance',   1),
('default','risk',         1),('default','document',     1),('default','operation',    1),
('default','sales',        1),('default','finance',      1)
ON DUPLICATE KEY UPDATE `subscribed`=VALUES(`subscribed`);


-- ============================================================
-- 5. 任务路由表
--    • 平台管理端：维护 tenant_id=NULL 的全局默认路由
--    • 租户管理端：可添加租户专属关键词映射（如内部术语）
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_task_routing` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`   VARCHAR(50)           DEFAULT NULL
                COMMENT 'NULL=平台全局默认; 有值=租户专属覆盖',
  `task_type`   VARCHAR(60)  NOT NULL COMMENT '任务类型标识',
  `agent_key`   VARCHAR(50)  NOT NULL COMMENT 'Agent标识',
  `priority`    TINYINT      NOT NULL DEFAULT 1 COMMENT '执行顺序（1=主，2=副）',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_task_agent` (`tenant_id`,`task_type`,`agent_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='任务类型到Agent路由（平台全局默认+租户可覆盖）';

INSERT INTO `sys_task_routing` (`tenant_id`,`task_type`,`agent_key`,`priority`) VALUES
-- 采购链路
(NULL,'purchase',             'purchase',    1),
(NULL,'replenish',            'purchase',    1),
(NULL,'supplier_select',      'purchase',    1),
(NULL,'supplier_evaluate',    'purchase',    1),(NULL,'supplier_evaluate',    'compliance',  2),
(NULL,'stock_alert',          'warehouse',   1),(NULL,'stock_alert',          'purchase',    2),
(NULL,'purchase_analysis',    'data_analysis',1),
(NULL,'purchase_order_full',  'purchase',    1),(NULL,'purchase_order_full',  'compliance',  2),
-- 仓储链路
(NULL,'warehouse_in',         'warehouse',   1),(NULL,'warehouse_in',         'quality',     2),
(NULL,'warehouse_out',        'warehouse',   1),(NULL,'warehouse_out',        'compliance',  2),
(NULL,'inventory_check',      'warehouse',   1),
(NULL,'inventory_move',       'warehouse',   1),
(NULL,'stocktake',            'warehouse',   1),
(NULL,'cold_chain_alert',     'warehouse',   1),(NULL,'cold_chain_alert',     'compliance',  2),
(NULL,'expiry_warning',       'warehouse',   1),(NULL,'expiry_warning',       'quality',     2),
-- 质管链路
(NULL,'quality_inspect',      'quality',     1),
(NULL,'qualification_verify', 'quality',     1),(NULL,'qualification_verify', 'compliance',  2),
(NULL,'defect_disposal',      'quality',     1),(NULL,'defect_disposal',      'warehouse',   2),
(NULL,'recall',               'quality',     1),(NULL,'recall',               'compliance',  2),(NULL,'recall','risk',3),
(NULL,'goods_return',         'quality',     1),
-- 物流链路
(NULL,'logistics',            'logistics',   1),
(NULL,'shipment',             'logistics',   1),(NULL,'shipment',             'compliance',  2),
(NULL,'logistics_exception',  'logistics',   1),(NULL,'logistics_exception',  'risk',        2),
-- 合规链路
(NULL,'compliance_check',     'compliance',  1),
(NULL,'traceability',         'compliance',  1),
(NULL,'gsp_audit',            'compliance',  1),
-- 文档链路
(NULL,'doc_ocr',              'document',    1),
(NULL,'doc_contract',         'document',    1),(NULL,'doc_contract',         'purchase',    2),
(NULL,'doc_gsp_record',       'document',    1),(NULL,'doc_gsp_record',       'compliance',  2),
(NULL,'doc_invoice',          'document',    1),(NULL,'doc_invoice',          'finance',     2),
-- 风控/财务
(NULL,'risk_assessment',      'risk',        1),
(NULL,'price_risk',           'risk',        1),(NULL,'price_risk',           'purchase',    2),
(NULL,'reconciliation',       'finance',     1),
(NULL,'reconciliation_full',  'finance',     1),
-- 操作类
(NULL,'operation_purchase',   'operation',   1),
(NULL,'operation_warehouse_in','operation',  1),
(NULL,'operation_traceability','operation',  1),
-- 通用链路
(NULL,'sales_order',          'sales',       1),
(NULL,'customer_query',       'sales',       1),
(NULL,'sales_analysis',       'sales',       1),
(NULL,'finance_recon',        'finance',     1),
(NULL,'invoice_query',        'finance',     1),
(NULL,'finance_analysis',     'finance',     1),(NULL,'finance_analysis',     'risk',        2),
(NULL,'logistics_track',      'logistics',   1),
(NULL,'delivery_schedule',    'logistics',   1)
ON DUPLICATE KEY UPDATE `priority`=VALUES(`priority`);


-- ============================================================
-- 6. 关键词路由表
--    • 平台管理端：维护 tenant_id=NULL 的通用关键词
--    • 租户管理端：可添加内部术语/行业词汇（tenant_id=自己）
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_keyword_routing` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`   VARCHAR(50)           DEFAULT NULL
                COMMENT 'NULL=平台通用关键词; 有值=租户专属关键词',
  `keyword`     VARCHAR(50)  NOT NULL COMMENT '触发关键词',
  `task_type`   VARCHAR(60)  NOT NULL COMMENT '映射到的任务类型',
  `priority`    INT          NOT NULL DEFAULT 10 COMMENT '越小越优先（长词优先）',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_keyword` (`tenant_id`,`keyword`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='关键词到任务类型映射（平台通用+租户可扩展专属词汇）';

INSERT INTO `sys_keyword_routing` (`tenant_id`,`keyword`,`task_type`,`priority`) VALUES
(NULL,'采购分析','purchase_analysis',1),(NULL,'采购报告','purchase_analysis',1),
(NULL,'采购汇总','purchase_analysis',1),(NULL,'采购趋势','purchase_analysis',1),
(NULL,'我要采购','operation_purchase',1),(NULL,'下采购单','operation_purchase',1),
(NULL,'发起采购','operation_purchase',1),(NULL,'采购下单','operation_purchase',1),
(NULL,'做入库','operation_warehouse_in',1),(NULL,'发起入库','operation_warehouse_in',1),
(NULL,'追溯上传','operation_traceability',1),
(NULL,'采购','purchase',10),(NULL,'补货','replenish',10),(NULL,'订货','replenish',10),
(NULL,'供应商选择','supplier_select',5),(NULL,'供应商评估','supplier_evaluate',5),(NULL,'供应商','supplier_select',10),
(NULL,'入库','warehouse_in',10),(NULL,'收货入库','warehouse_in',5),(NULL,'验收入库','warehouse_in',5),
(NULL,'出库','warehouse_out',10),(NULL,'盘点','stocktake',10),(NULL,'移库','inventory_move',10),
(NULL,'库存','inventory_check',10),(NULL,'库存告警','stock_alert',5),
(NULL,'温湿度','cold_chain_alert',5),(NULL,'冷链','cold_chain_alert',10),(NULL,'冷链告警','cold_chain_alert',5),
(NULL,'效期','expiry_warning',10),(NULL,'过期','expiry_warning',10),(NULL,'近效期','expiry_warning',5),
(NULL,'质检','quality_inspect',10),(NULL,'验收','quality_inspect',10),
(NULL,'不合格品','defect_disposal',5),(NULL,'隔离','defect_disposal',10),
(NULL,'召回','recall',10),(NULL,'退货','goods_return',10),
(NULL,'首营','qualification_verify',10),(NULL,'资质','qualification_verify',10),
(NULL,'物流异常','logistics_exception',5),(NULL,'发货','shipment',10),
(NULL,'物流','logistics',10),(NULL,'配送','logistics',10),
(NULL,'物流追踪','logistics_track',5),(NULL,'运单','logistics_track',10),
(NULL,'合规','compliance_check',10),(NULL,'GSP','compliance_check',10),(NULL,'gsp','compliance_check',10),
(NULL,'追溯','traceability',10),(NULL,'GSP审计','gsp_audit',5),(NULL,'飞检','gsp_audit',10),
(NULL,'随货同行单','doc_ocr',5),(NULL,'OCR','doc_ocr',10),(NULL,'证件识别','doc_ocr',5),
(NULL,'合同','doc_contract',10),(NULL,'台账','doc_gsp_record',10),(NULL,'GSP台账','doc_gsp_record',5),
(NULL,'发票核验','doc_invoice',5),
(NULL,'价格异常','price_risk',5),
(NULL,'对账','reconciliation',10),(NULL,'全量对账','reconciliation_full',5),(NULL,'财务对账','reconciliation_full',5),
(NULL,'风险','risk_assessment',10),(NULL,'回款','risk_assessment',10),
(NULL,'销售订单','sales_order',5),(NULL,'下单','sales_order',10),
(NULL,'客户信息','customer_query',5),(NULL,'销售分析','sales_analysis',5),
(NULL,'销售数据','sales_analysis',5),(NULL,'发票','invoice_query',10),
(NULL,'财务分析','finance_analysis',5)
ON DUPLICATE KEY UPDATE `task_type`=VALUES(`task_type`), `priority`=VALUES(`priority`);


-- ============================================================
-- 7. 技能定义表
--    分三类：
--    ① 平台内置技能   is_builtin=1, tenant_id=NULL
--      → 平台管理端维护，所有租户可见可订阅
--    ② 租户订阅内置技能 → 通过 sys_tenant_skill 表管理
--    ③ 租户自定义技能  is_builtin=0, tenant_id=租户ID
--      → 租户管理端创建，仅本租户可用
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_skill` (
  `skill_id`      VARCHAR(60)  NOT NULL COMMENT '技能ID（内置全局唯一；自定义建议加租户前缀）',
  `tenant_id`     VARCHAR(50)           DEFAULT NULL
                  COMMENT 'NULL=平台内置技能; 有值=租户私有自定义技能',
  `name`          VARCHAR(100) NOT NULL COMMENT '技能名称',
  `description`   TEXT                  COMMENT '技能描述',
  `industry`      VARCHAR(50)  NOT NULL DEFAULT '通用',
  `tags`          VARCHAR(255)          COMMENT '标签，逗号分隔',
  `input_schema`  JSON                  COMMENT '入参JSON Schema',
  `output_schema` JSON                  COMMENT '出参JSON Schema',
  `requires_rpa`  TINYINT(1)   NOT NULL DEFAULT 0,
  `requires_http` TINYINT(1)   NOT NULL DEFAULT 0,
  `allowed_roles` VARCHAR(200) NOT NULL DEFAULT 'admin,user',
  `enabled`       TINYINT(1)   NOT NULL DEFAULT 1
                  COMMENT '平台上架状态(内置技能)或租户启用状态(自定义技能)',
  `is_builtin`    TINYINT(1)   NOT NULL DEFAULT 1
                  COMMENT '1=平台内置(tenant_id=NULL); 0=租户自定义(tenant_id有值)',
  `created_at`    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`skill_id`),
  KEY `idx_tenant_id` (`tenant_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='技能目录（平台内置+租户自定义，通过sys_tenant_skill订阅）';

INSERT INTO `sys_skill`
  (`skill_id`,`tenant_id`,`name`,`description`,`industry`,`tags`,`input_schema`,`output_schema`,`requires_rpa`,`requires_http`,`allowed_roles`,`enabled`,`is_builtin`)
VALUES
-- 通用内置技能
('web_search',         NULL,'网络搜索',    '通过搜索引擎获取最新网络信息，适用于查询实时数据、新闻、政策等',
 '通用','搜索,信息获取,实时数据','{"query":"string","max_results":"integer"}','{"results":"list","total":"integer"}',0,1,'admin,user',1,1),
('data_query',         NULL,'数据查询',    '查询业务系统中的数据，支持按条件过滤和聚合统计',
 '通用','数据,查询,统计','{"table":"string","filters":"object","fields":"list"}','{"data":"list","total":"integer","summary":"object"}',0,0,'admin,user',1,1),
('document_parse',     NULL,'文档解析',    '解析PDF/Word/Excel文档，提取结构化数据',
 '通用','文档,OCR,解析','{"file_path":"string","file_type":"string"}','{"content":"string","tables":"list","metadata":"object"}',0,0,'admin,user',1,1),
('report_generate',    NULL,'报告生成',    '根据数据自动生成结构化分析报告，支持Markdown和PDF格式',
 '通用','报告,分析,导出','{"data":"object","template":"string","format":"string"}','{"report_content":"string","file_path":"string"}',0,0,'admin,user',1,1),
('notification_send',  NULL,'消息通知',    '发送业务通知，支持企业微信、短信、邮件等渠道',
 '通用','通知,消息,提醒','{"channel":"string","recipient":"string","content":"string"}','{"success":"boolean","message_id":"string"}',0,1,'admin,user',1,1),
-- 销售内置技能
('sales_order_create', NULL,'销售订单创建','在销售系统中创建新的销售订单',
 '医药','销售,订单,创建','{"customer":"string","items":"list","delivery_date":"string"}','{"order_id":"string","status":"string"}',0,1,'admin,sales',1,1),
('sales_data_analysis',NULL,'销售数据分析','分析销售数据，生成销售报表和趋势分析',
 '医药','销售,分析,报表','{"period":"string","dimensions":"list"}','{"report":"object","charts":"list"}',0,0,'admin,sales,user',1,1),
('customer_query',     NULL,'客户查询',    '查询客户基本信息、历史订单、账期等',
 '医药','客户,查询,账期','{"customer_name":"string","customer_id":"string"}','{"customer_info":"object","orders":"list"}',0,1,'admin,sales,user',1,1),
-- 采购内置技能
('purchase_order_create',NULL,'采购订单创建','在采购系统中创建新的采购订单',
 '医药','采购,订单,创建','{"supplier":"string","items":"list","delivery_date":"string"}','{"order_id":"string","status":"string"}',0,1,'admin,purchase',1,1),
('supplier_compare',   NULL,'供应商比价',  '对同一商品的多个供应商进行价格和条件比较',
 '医药','采购,供应商,比价','{"drug_name":"string","quantity":"number"}','{"suppliers":"list","recommendation":"string"}',0,1,'admin,purchase,user',1,1),
-- 财务内置技能
('financial_reconciliation',NULL,'财务对账','核对采购/销售单据与财务凭证，识别差异',
 '医药','财务,对账,发票','{"period":"string","type":"string"}','{"matched":"list","unmatched":"list","diff_amount":"number"}',0,1,'admin,finance',1,1),
('invoice_query',      NULL,'发票查询',    '查询发票信息，核验发票真伪和税额',
 '医药','财务,发票,税务','{"invoice_no":"string","invoice_code":"string"}','{"invoice_info":"object","is_valid":"boolean"}',0,1,'admin,finance,user',1,1),
-- 运营内置技能
('operation_dashboard',NULL,'运营看板',    '实时获取运营核心KPI数据，生成运营看板',
 '医药','运营,看板,KPI','{"date_range":"string","metrics":"list"}','{"kpis":"object","charts":"list"}',0,1,'admin,user',1,1),
('inventory_forecast', NULL,'库存预测',    '基于历史数据预测商品需求量和最优库存水位',
 '医药','库存,预测,补货','{"drug_name":"string","forecast_days":"integer"}','{"forecast":"list","safety_stock":"number","reorder_point":"number"}',0,0,'admin,purchase,user',1,1),
-- 物流内置技能
('logistics_track',    NULL,'物流追踪',    '查询运单实时状态，获取物流轨迹',
 '医药','物流,追踪,运单','{"waybill_no":"string"}','{"status":"string","tracks":"list","estimated_delivery":"string"}',0,1,'admin,user',1,1),
('delivery_schedule',  NULL,'配送计划',    '生成最优配送计划，分配运力和路线',
 '医药','物流,配送,路线','{"orders":"list","date":"string"}','{"schedule":"list","estimated_cost":"number"}',0,0,'admin,logistics',1,1),
-- 采购分析内置技能
('purchase_h1_aggregate',    NULL,'采购上半年汇总',  '汇总上半年采购数据，按月/品类/供应商分组统计金额和数量',
 '医药','采购,汇总,统计','{"year":"integer","period":"string"}','{"summary":"object","charts":"list"}',0,1,'admin,purchase,user',1,1),
('purchase_trend_analysis',  NULL,'采购趋势分析',    '分析采购金额、数量、品种数的月度趋势，识别季节性规律',
 '医药','采购,趋势,分析','{"year":"integer","months":"list"}','{"trends":"list","insights":"list"}',0,1,'admin,purchase,user',1,1),
('goods_demand_forecast',    NULL,'商品需求预测',    '基于历史采购和销售数据预测各品类下半年需求量',
 '医药','预测,需求,采购','{"drug_names":"list","forecast_period":"string"}','{"forecasts":"list","confidence":"string"}',0,1,'admin,purchase,user',1,1),
('supplier_h1_evaluation',   NULL,'供应商上半年评估','评估供应商上半年综合表现，输出A/B/C/D评级',
 '医药','供应商,评估,评级','{"year":"integer"}','{"evaluations":"list","summary":"object"}',0,1,'admin,purchase,user',1,1),
('h2_replenishment_plan',    NULL,'下半年补货计划',  '根据需求预测和安全库存生成下半年分月补货计划和预算',
 '医药','补货,计划,预算','{"year":"integer","budget_limit":"number"}','{"plan":"list","total_budget":"number"}',0,1,'admin,purchase,user',1,1),
('purchase_anomaly_detection',NULL,'采购异常检测',   '识别价格异常、数量异常、频次异常的采购单',
 '医药','采购,异常,风控','{"period":"string","threshold":"number"}','{"anomalies":"list","risk_level":"string"}',0,1,'admin,purchase,user',1,1)
ON DUPLICATE KEY UPDATE `name`=VALUES(`name`),
                        `description`=VALUES(`description`),
                        `enabled`=VALUES(`enabled`);


-- ============================================================
-- 7b. 租户技能订阅表
--     • 租户管理端：从 sys_skill(is_builtin=1, enabled=1) 中勾选订阅
--     • 未在此表中订阅的内置技能，该租户的Agent不可调用
--     • 租户自定义技能(is_builtin=0)无需订阅，直接通过 tenant_id 归属
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_tenant_skill` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`   VARCHAR(50)  NOT NULL COMMENT '租户ID',
  `skill_id`    VARCHAR(60)  NOT NULL COMMENT '技能ID，对应 sys_skill.skill_id',
  `subscribed`  TINYINT(1)   NOT NULL DEFAULT 1 COMMENT '1=已订阅; 0=已取消订阅',
  `created_at`  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_skill` (`tenant_id`,`skill_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='租户技能订阅表（租户管理端从内置技能目录中勾选）';

-- 默认租户订阅所有内置技能
INSERT INTO `sys_tenant_skill` (`tenant_id`,`skill_id`,`subscribed`) VALUES
('default','web_search',1),('default','data_query',1),('default','document_parse',1),
('default','report_generate',1),('default','notification_send',1),
('default','sales_order_create',1),('default','sales_data_analysis',1),('default','customer_query',1),
('default','purchase_order_create',1),('default','supplier_compare',1),
('default','financial_reconciliation',1),('default','invoice_query',1),
('default','operation_dashboard',1),('default','inventory_forecast',1),
('default','logistics_track',1),('default','delivery_schedule',1),
('default','purchase_h1_aggregate',1),('default','purchase_trend_analysis',1),
('default','goods_demand_forecast',1),('default','supplier_h1_evaluation',1),
('default','h2_replenishment_plan',1),('default','purchase_anomaly_detection',1)
ON DUPLICATE KEY UPDATE `subscribed`=VALUES(`subscribed`);


-- ============================================================
-- 8. 行业配置表（平台管理端维护，租户只读）
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_industry` (
  `industry_key`   VARCHAR(50)  NOT NULL COMMENT '行业标识',
  `industry_name`  VARCHAR(50)  NOT NULL COMMENT '行业显示名',
  `default_agents` VARCHAR(500) NOT NULL COMMENT '新建租户时的默认Agent列表，逗号分隔',
  `default_skills` VARCHAR(500)          COMMENT '新建租户时的默认技能列表，逗号分隔（NULL=全量）',
  `sort_order`     INT          NOT NULL DEFAULT 0,
  PRIMARY KEY (`industry_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='行业配置（平台管理端维护，控制新建租户时的默认订阅）';

INSERT INTO `sys_industry` VALUES
('医药','医药', 'purchase,data_analysis,warehouse,quality,logistics,compliance,risk,document,operation',
 'web_search,data_query,document_parse,report_generate,notification_send,purchase_order_create,supplier_compare,financial_reconciliation,invoice_query,operation_dashboard,inventory_forecast,logistics_track,delivery_schedule,purchase_h1_aggregate,purchase_trend_analysis,goods_demand_forecast,supplier_h1_evaluation,h2_replenishment_plan,purchase_anomaly_detection',1),
('电商','电商', 'sales,logistics,finance',
 'web_search,data_query,sales_order_create,sales_data_analysis,customer_query,logistics_track,delivery_schedule,invoice_query,financial_reconciliation',2),
('制造','制造', 'purchase,data_analysis,logistics,finance',
 'web_search,data_query,purchase_order_create,supplier_compare,logistics_track,financial_reconciliation',3),
('零售','零售', 'sales,finance',
 'web_search,data_query,sales_order_create,sales_data_analysis,customer_query,invoice_query',4),
('物流','物流', 'logistics,finance,risk',
 'web_search,data_query,logistics_track,delivery_schedule,financial_reconciliation',5),
('金融','金融', 'finance,risk,compliance',
 'web_search,data_query,financial_reconciliation,invoice_query,report_generate',6),
('通用','通用', 'purchase,data_analysis,warehouse,quality,logistics,compliance,risk,document,operation,sales,finance',
 NULL,7)
ON DUPLICATE KEY UPDATE `default_agents`=VALUES(`default_agents`),
                        `default_skills`=VALUES(`default_skills`);


-- ============================================================
-- 9. 角色定义表（平台管理端维护，所有租户共用角色体系）
--    新增 platform_admin 角色，与租户 admin 严格区分
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_role` (
  `role_key`      VARCHAR(50)  NOT NULL COMMENT '角色标识',
  `role_name`     VARCHAR(100) NOT NULL COMMENT '角色显示名称',
  `description`   VARCHAR(255)          COMMENT '角色说明',
  `scope`         VARCHAR(20)  NOT NULL DEFAULT 'tenant'
                  COMMENT '作用域: platform=平台级; tenant=租户级',
  `is_admin`      TINYINT(1)   NOT NULL DEFAULT 0 COMMENT '是否管理员角色',
  PRIMARY KEY (`role_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='角色定义（平台管理端维护，scope区分平台级与租户级角色）';

INSERT INTO `sys_role` VALUES
-- 平台级角色
('platform_admin', '平台超级管理员', '管理所有租户、Agent目录、Skill目录、模型池、行业配置等平台资源', 'platform', 1),
-- 租户级角色
('admin',      '租户管理员', '管理本租户用户、订阅Agent和技能、覆盖配置', 'tenant', 1),
('user',       '普通用户',   '基础查询和对话权限',                         'tenant', 0),
('sales',      '销售人员',   '销售相关Agent权限',                          'tenant', 0),
('purchase',   '采购人员',   '采购相关Agent权限',                          'tenant', 0),
('finance',    '财务人员',   '财务相关Agent权限',                          'tenant', 0),
('operation',  '运营人员',   '运营看板和操作权限',                         'tenant', 0),
('logistics',  '物流人员',   '物流相关Agent权限',                          'tenant', 0),
('compliance', '合规人员',   '合规审查相关Agent权限',                      'tenant', 0)
ON DUPLICATE KEY UPDATE `role_name`=VALUES(`role_name`), `scope`=VALUES(`scope`);


-- ============================================================
-- 10. 用户表（tenant_id=NULL 表示平台级账号）
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_user` (
  `user_id`       VARCHAR(36)  NOT NULL COMMENT '用户ID（UUID）',
  `username`      VARCHAR(50)  NOT NULL COMMENT '登录用户名',
  `password`      VARCHAR(64)  NOT NULL COMMENT 'SHA256密码哈希',
  `display_name`  VARCHAR(100) NOT NULL COMMENT '显示名称',
  `role`          VARCHAR(50)  NOT NULL DEFAULT 'user' COMMENT '角色',
  `tenant_id`     VARCHAR(50)           DEFAULT NULL
                  COMMENT 'NULL=平台级账号(platform_admin); 有值=归属租户',
  `enabled`       TINYINT(1)   NOT NULL DEFAULT 1,
  `default_agent` VARCHAR(100)          DEFAULT NULL COMMENT '用户默认关联的 Agent key，会话时自动选中',
  `created_at`    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`user_id`),
  UNIQUE KEY `uk_username` (`username`),
  KEY `idx_tenant_id` (`tenant_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='用户表（tenant_id=NULL为平台级账号）';

-- 为已存在的表补充 default_agent 字段（存量数据库迁移）
ALTER TABLE `sys_user` ADD COLUMN IF NOT EXISTS `default_agent` VARCHAR(100) DEFAULT NULL COMMENT '用户默认关联的 Agent key，会话时自动选中';

INSERT INTO `sys_user` (`user_id`,`username`,`password`,`display_name`,`role`,`tenant_id`) VALUES
-- 平台超级管理员（tenant_id=NULL，无租户归属）
('00000000-0000-0000-0000-000000000001','platform','SHA2(''platform123'',256)','平台超级管理员','platform_admin',NULL),
-- 默认租户管理员
('00000000-0000-0000-0000-000000000002','admin',   SHA2('admin123',256),       '租户管理员',    'admin',         'default'),
-- 默认租户普通用户
('00000000-0000-0000-0000-000000000003','test',    SHA2('test123', 256),       '测试用户',      'user',          'default')
ON DUPLICATE KEY UPDATE `display_name`=VALUES(`display_name`);


-- ============================================================
-- 11. 租户表（平台管理端创建和管理）
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_tenant` (
  `tenant_id`    VARCHAR(50)  NOT NULL COMMENT '租户ID',
  `tenant_name`  VARCHAR(100) NOT NULL COMMENT '租户名称',
  `industry`     VARCHAR(50)  NOT NULL DEFAULT '通用' COMMENT '所属行业',
  `enabled`      TINYINT(1)   NOT NULL DEFAULT 1,
  `created_at`   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `remark`       VARCHAR(255)          COMMENT '备注',
  PRIMARY KEY (`tenant_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='租户主表（平台管理端维护）';

-- 创建租户时，触发器或业务代码应自动初始化：
--   sys_tenant_agent（按 sys_industry.default_agents 勾选）
--   sys_tenant_skill （按 sys_industry.default_skills 勾选）
INSERT INTO `sys_tenant` VALUES
('default','默认租户','医药',1,NOW(),'系统默认租户')
ON DUPLICATE KEY UPDATE `tenant_name`=VALUES(`tenant_name`);

-- ============================================================
-- 11b. 租户自定义角色表
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_tenant_role` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`   VARCHAR(50)  NOT NULL COMMENT '租户ID',
  `role_key`    VARCHAR(50)  NOT NULL COMMENT '角色标识（英文小写）',
  `role_name`   VARCHAR(100) NOT NULL COMMENT '角色显示名称',
  `description` VARCHAR(255)          DEFAULT '' COMMENT '角色描述',
  `color`       VARCHAR(20)           DEFAULT '#0ea5e9' COMMENT '显示颜色',
  `sort_order`  INT          NOT NULL DEFAULT 99,
  `enabled`     TINYINT(1)   NOT NULL DEFAULT 1,
  `created_at`  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_role` (`tenant_id`, `role_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='租户自定义角色表';


-- ============================================================
-- 12. 系统提示词模板表
--     • 平台管理端：维护 tenant_id=NULL 的全局模板
--     • 租户管理端：可创建 tenant_id=自己 的完全覆盖模板
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_prompt_template` (
  `id`            INT          NOT NULL AUTO_INCREMENT,
  `template_key`  VARCHAR(100) NOT NULL COMMENT '模板标识（如 default_system）',
  `tenant_id`     VARCHAR(50)           DEFAULT NULL
                  COMMENT 'NULL=平台全局默认; 有值=租户自定义覆盖',
  `template_name` VARCHAR(100) NOT NULL COMMENT '模板名称',
  `content`       TEXT         NOT NULL COMMENT '提示词内容（支持{变量}占位符）',
  `variables`     VARCHAR(255)          COMMENT '变量列表，逗号分隔',
  `scene`         VARCHAR(50)           COMMENT '适用场景',
  `enabled`       TINYINT(1)   NOT NULL DEFAULT 1,
  `updated_at`    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_key_tenant` (`template_key`,`tenant_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='系统提示词模板（平台全局默认+租户覆盖）';

INSERT INTO `sys_prompt_template` (`template_key`,`tenant_id`,`template_name`,`content`,`variables`,`scene`) VALUES
('default_system', NULL, '默认系统提示词',
 '你是医药供应链智能助手，专注于医药采购、库存管理、物流配送、合规审查、风险管控和财务对账等领域。\n回答简洁专业，使用 Markdown 格式，重要内容加粗，列表用 - 符号。\n当前日期：{current_date}',
 'current_date','chat')
ON DUPLICATE KEY UPDATE `content`=VALUES(`content`);


-- ============================================================
-- 13. 消息存储表（tenant_id 冗余字段，便于分区查询和数据清理）
-- ============================================================
CREATE TABLE IF NOT EXISTS `chat_message` (
  `id`          BIGINT       NOT NULL AUTO_INCREMENT,
  `session_id`  VARCHAR(36)  NOT NULL COMMENT '会话ID',
  `tenant_id`   VARCHAR(50)  NOT NULL DEFAULT 'default' COMMENT '冗余租户ID，便于按租户查询/清理',
  `role`        VARCHAR(20)  NOT NULL COMMENT 'user/assistant/system/tool',
  `content`     LONGTEXT     NOT NULL COMMENT '消息内容',
  `agent_name`  VARCHAR(50)           COMMENT '响应的Agent名称',
  `model_used`  VARCHAR(50)           COMMENT '使用的模型',
  `tool_calls`  JSON                  COMMENT '工具调用记录',
  `created_at`  DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  PRIMARY KEY (`id`),
  KEY `idx_session_id`    (`session_id`),
  KEY `idx_tenant_created`(`tenant_id`,`created_at`),
  KEY `idx_created_at`    (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话消息记录';


-- ============================================================
-- 14. 会话表（已有 tenant_id，数据隔离正确）
-- ============================================================
CREATE TABLE IF NOT EXISTS `chat_session` (
  `session_id`  VARCHAR(36)  NOT NULL COMMENT '会话ID（UUID）',
  `username`    VARCHAR(50)  NOT NULL COMMENT '所属用户',
  `tenant_id`   VARCHAR(50)  NOT NULL DEFAULT 'default' COMMENT '所属租户',
  `title`       VARCHAR(100)          COMMENT '会话标题',
  `agent_key`   VARCHAR(50)           COMMENT '绑定的Agent',
  `created_at`  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`session_id`),
  KEY `idx_username`   (`username`),
  KEY `idx_tenant_id`  (`tenant_id`),
  KEY `idx_updated_at` (`updated_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话会话表';


-- ============================================================
-- 15. 租户模型配置表
--     • 租户管理端：为本租户各模型配置专属 API Key
--     • 平台管理端在调用模型时，优先使用租户 Key，不存在则用平台默认
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_tenant_model` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`   VARCHAR(50)  NOT NULL COMMENT '租户ID',
  `model_key`   VARCHAR(50)  NOT NULL COMMENT '模型标识，对应 sys_model.model_key',
  `api_key`     VARCHAR(512) NOT NULL COMMENT '租户自有 API Key（明文存储，生产建议加密）',
  `created_at`  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_tenant_model` (`tenant_id`, `model_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='租户模型配置（租户管理端维护，API Key 优先级高于平台默认Key）';


-- ============================================================
-- 16. 数据库连接配置表（租户管理端维护）
--     • 一个连接可被多个数据源复用
--     • 密码明文存储（生产建议加密）
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_db_connection` (
  `conn_id`     VARCHAR(36)   NOT NULL COMMENT '连接ID（conn_xxxxx）',
  `tenant_id`   VARCHAR(50)   NOT NULL COMMENT '所属租户ID',
  `name`        VARCHAR(100)  NOT NULL COMMENT '连接名称',
  `description` VARCHAR(255)           DEFAULT '' COMMENT '描述',
  `db_type`     VARCHAR(20)   NOT NULL COMMENT 'mysql/postgresql/sqlite',
  `host`        VARCHAR(255)           DEFAULT '' COMMENT '主机地址',
  `port`        INT            NOT NULL DEFAULT 3306 COMMENT '端口',
  `db_name`     VARCHAR(255)  NOT NULL COMMENT '数据库名/SQLite文件路径',
  `db_user`     VARCHAR(100)           DEFAULT '' COMMENT '用户名',
  `db_password` VARCHAR(512)           DEFAULT '' COMMENT '密码（明文，生产建议加密）',
  `timeout`     INT            NOT NULL DEFAULT 30 COMMENT '连接超时秒数',
  `created_at`  DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`  DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`conn_id`),
  KEY `idx_tenant_id` (`tenant_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='数据库连接配置（租户管理端维护，一个连接可被多个数据源复用）';


-- ============================================================
-- 17. 数据源配置表（租户管理端维护）
--     • 支持 json_upload / erp_http / csv_file / db_query 四种类型
--     • json_upload 的 inline_data 存入 JSON 字段
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_datasource` (
  `ds_id`               VARCHAR(36)   NOT NULL COMMENT '数据源ID（ds_xxxxx）',
  `tenant_id`           VARCHAR(50)   NOT NULL COMMENT '所属租户ID',
  `ds_type`             VARCHAR(20)   NOT NULL COMMENT 'json_upload/erp_http/csv_file/db_query',
  `name`                VARCHAR(100)  NOT NULL COMMENT '展示名称',
  `description`         VARCHAR(255)           DEFAULT '',
  `is_active`           TINYINT(1)    NOT NULL DEFAULT 1 COMMENT '1=活跃数据源',
  `seasonal_index`      JSON                   COMMENT '各月季节指数',
  `target_agents`       JSON                   COMMENT '可使用此数据源的Agent列表（空=所有）',

  -- json_upload
  `inline_data`         LONGTEXT               COMMENT 'JSON上传的内联数据（orders/stock/suppliers）',

  -- erp_http
  `erp_base_url`        VARCHAR(255)           DEFAULT '',
  `erp_orders_path`     VARCHAR(255)           DEFAULT '/purchase/orders',
  `erp_stock_path`      VARCHAR(255)           DEFAULT '',
  `erp_suppliers_path`  VARCHAR(255)           DEFAULT '',
  `erp_headers`         JSON                   COMMENT 'HTTP请求头',
  `erp_params`          JSON                   COMMENT '附加查询参数',
  `erp_timeout`         INT                    DEFAULT 30,

  -- csv_file
  `csv_orders_file`     VARCHAR(255)           DEFAULT '',
  `csv_stock_file`      VARCHAR(255)           DEFAULT '',
  `csv_suppliers_file`  VARCHAR(255)           DEFAULT '',

  -- db_query
  `db_conn_id`          VARCHAR(36)            DEFAULT '' COMMENT '关联 sys_db_connection.conn_id',
  `db_query_mode`       VARCHAR(20)            DEFAULT 'table' COMMENT 'table/sql/ai',
  `db_orders_table`     VARCHAR(255)           DEFAULT '',
  `db_orders_fields`    TEXT                   COMMENT '字段映射JSON',
  `db_orders_where`     TEXT                   COMMENT 'WHERE条件',
  `db_orders_limit`     INT                    DEFAULT 10000,
  `db_stock_table`      VARCHAR(255)           DEFAULT '',
  `db_stock_fields`     TEXT,
  `db_stock_where`      TEXT,
  `db_suppliers_table`  VARCHAR(255)           DEFAULT '',
  `db_suppliers_fields` TEXT,
  `db_suppliers_where`  TEXT,
  `db_orders_sql`       TEXT                   COMMENT '自定义订单SQL',
  `db_stock_sql`        TEXT,
  `db_suppliers_sql`    TEXT,
  `db_query_params`     JSON                   COMMENT '运行时参数',
  `db_table_schemas`    TEXT                   COMMENT 'AI模式表结构描述',

  `created_at`          DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at`          DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`ds_id`),
  KEY `idx_tenant_id`   (`tenant_id`),
  KEY `idx_tenant_active`(`tenant_id`, `is_active`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='数据源配置（租户管理端维护，支持四种数据来源类型）';




SET FOREIGN_KEY_CHECKS = 1;

-- ============================================================
-- 18. 租户外网开放 API Key 表
--     • 每个租户可拥有多个 Key（同时只有一个 active 状态生效）
--     • key_hash 存 SHA256 摘要，原始值只在生成时返回一次，不落库
--     • expires_at = NULL 表示永不过期
--     • status: active=生效 / revoked=已撤销 / expired=已过期
-- ============================================================
CREATE TABLE IF NOT EXISTS `sys_tenant_open_key` (
  `id`          INT          NOT NULL AUTO_INCREMENT,
  `tenant_id`   VARCHAR(50)  NOT NULL  COMMENT '所属租户ID',
  `key_hash`    VARCHAR(64)  NOT NULL  COMMENT 'SHA256(原始 key) hex，唯一索引防碰撞',
  `key_prefix`  VARCHAR(12)  NOT NULL  COMMENT 'key 前8位（oak_xxxx），便于日志识别，不泄露全文）',
  `label`       VARCHAR(100)           DEFAULT '' COMMENT '用途备注，如"Java集成"',
  `status`      VARCHAR(10)  NOT NULL  DEFAULT 'active'
                COMMENT 'active=生效; revoked=已撤销; expired=系统标记已过期',
  `expires_at`  DATETIME               DEFAULT NULL COMMENT '过期时间，NULL=永不过期',
  `last_used_at`DATETIME               DEFAULT NULL COMMENT '最近一次成功调用时间',
  `created_at`  DATETIME     NOT NULL  DEFAULT CURRENT_TIMESTAMP,
  `updated_at`  DATETIME     NOT NULL  DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_key_hash` (`key_hash`),
  KEY `idx_tenant_status` (`tenant_id`, `status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
  COMMENT='租户外网 API Key（key 明文不入库，只存 SHA256 摘要）';

-- default 租户预置一条记录（key 由应用启动时首次生成，此处仅占位结构）
-- 生产环境应通过 POST /tenants/default/open-api-key 接口生成真实 Key

-- ============================================================
-- 代码层读取逻辑说明
-- ============================================================
--
-- 【A】带 tenant_id 覆盖的表（sys_config / sys_scene_routing /
--       sys_task_routing / sys_keyword_routing / sys_prompt_template）
--   优先取租户专属记录，不存在则 fallback 到平台默认（tenant_id=NULL）:
--
--   SELECT config_value FROM sys_config
--   WHERE config_key = 'RPA_API_BASE'
--     AND (tenant_id = ? OR tenant_id IS NULL)
--   ORDER BY (tenant_id IS NULL) ASC   -- 租户行排前面
--   LIMIT 1;
--
-- 【B】Agent 两层合并（sys_agent + sys_tenant_agent）
--   平台上架状态 AND 租户已订阅 AND 覆盖值优先:
--
--   SELECT
--     a.agent_key, a.agent_name, a.icon, a.color,
--     COALESCE(ta.subscribed,     1)              AS enabled,
--     COALESCE(ta.rag_categories, a.rag_categories) AS rag_categories,
--     COALESCE(ta.default_model,  a.default_model)  AS default_model,
--     ta.custom_prompt
--   FROM sys_agent a
--   LEFT JOIN sys_tenant_agent ta
--     ON ta.agent_key = a.agent_key AND ta.tenant_id = ?
--   WHERE a.enabled = 1                  -- 平台已上架
--     AND COALESCE(ta.subscribed, 1) = 1 -- 租户已订阅（未配置时默认视为已订阅）
--   ORDER BY a.sort_order;
--
-- 【C】Skill 三层读取（内置订阅 + 租户自定义）:
--
--   -- 内置技能（已上架 + 租户已订阅）
--   SELECT s.* FROM sys_skill s
--   JOIN sys_tenant_skill ts
--     ON ts.skill_id = s.skill_id AND ts.tenant_id = ? AND ts.subscribed = 1
--   WHERE s.is_builtin = 1 AND s.enabled = 1
--   UNION ALL
--   -- 租户自定义技能
--   SELECT * FROM sys_skill
--   WHERE is_builtin = 0 AND tenant_id = ? AND enabled = 1;
--
-- 【D】平台管理端权限校验（应用层）:
--   role = 'platform_admin' AND tenant_id IS NULL → 可操作所有平台级表
--   role = 'admin'          AND tenant_id = xxx   → 只可操作 sys_tenant_agent /
--                                                    sys_tenant_skill / 本租户用户等
-- ============================================================
