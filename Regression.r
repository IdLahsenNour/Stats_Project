# ================= 0. PACKAGES =================
# Keep install lines commented out (installing while packages are loaded causes lock errors).
# Needed: glmnet, dplyr, ggplot2, mgcv (ships with R), rstanarm, rstudioapi

library(glmnet)
library(dplyr)
library(ggplot2)
library(mgcv)
library(rstanarm)

set.seed(42)
dir.create("figures", showWarnings = FALSE)

RUN_BAYES  <- TRUE            
drop_vars  <- character(0)    


# load and set up data
dat <- read.csv("data.csv")

# recode grade: tiny reference group made the dummies unstable 
# The cleaning script dropped the lowest grade as the reference, which is very rare.
# Rebuild grade as: below2 (<= -2, incl. old reference), m1 (-1), mod (0), above (>= 1),
# and use the LARGEST category as the reference.
gcols <- grep("^grade_", names(dat), value = TRUE)
if (length(gcols) > 0) {
  gvals <- as.numeric(sub("^\\.", "-", sub("^grade_", "", gcols)))
  if (any(is.na(gvals))) stop("Could not parse grade values from: ", paste(gcols, collapse = ", "))
  gmat <- as.matrix(dat[gcols])
  has_dummy <- rowSums(gmat) > 0
  gval <- ifelse(has_dummy, as.numeric(gmat %*% gvals), min(gvals) - 1)
  cat("Grade relative to modal grade (lowest value = old reference group):\n")
  print(table(gval))
  
  gcat <- factor(ifelse(gval <= -2, "below2",
                        ifelse(gval == -1, "m1", "mod")))   # >= 0 merged into the modal group (only 20 students are above)
  tab <- table(gcat)
  ref <- names(which.max(tab))
  cat("New grade categories:\n"); print(tab)
  cat("Grade reference category:", ref, "\n")
  if (any(tab < 100)) warning("A grade category has fewer than 100 students: ",
                              paste(names(tab)[tab < 100], collapse = ", "))
  
  dat <- dat[setdiff(names(dat), gcols)]
  for (lv in setdiff(levels(gcat), ref)) dat[[paste0("grade_", lv)]] <- as.integer(gcat == lv)
}

non_pred <- c("CNT", "CNTSCHID", "CNTSTUID", "W_FSTUWT",
              paste0("PV", 1:10), "split", "y")
preds <- setdiff(names(dat), non_pred)

# drop columns that are entirely missing (parent-questionnaire scales not collected in Spain)
all_na <- preds[sapply(dat[preds], function(x) all(is.na(x)))]
if (length(all_na) > 0) cat("Dropping all-NA columns:", paste(all_na, collapse = ", "), "\n")
preds <- setdiff(preds, c(all_na, drop_vars))

bad <- preds[!sapply(dat[preds], is.numeric)]
if (length(bad) > 0) stop("Non-numeric predictors: ", paste(bad, collapse = ", "))

is_dummy <- sapply(dat[preds], function(x) all(x %in% c(0, 1)))
dummy_names <- preds[is_dummy]

cat("n =", nrow(dat), "| schools =", n_distinct(dat$CNTSCHID),
    "| d =", length(preds), "\n")

train <- filter(dat, split == "train")
test  <- filter(dat, split == "test")
X_train <- as.matrix(train[, preds]); y_train <- train$y
X_test  <- as.matrix(test[, preds]);  y_test  <- test$y

cat("train:", nrow(train), "students,", n_distinct(train$CNTSCHID), "schools\n")
cat("test: ", nrow(test),  "students,", n_distinct(test$CNTSCHID),  "schools\n")

# Metrics (R2 is against the training mean, so it is a strict out-of-sample R2)
rmse <- function(y, yhat) sqrt(mean((y - yhat)^2))
r2   <- function(y, yhat) 1 - sum((y - yhat)^2) / sum((y - mean(y_train))^2)

add_result <- function(name, pred, n_params)
  data.frame(model = name, rmse = rmse(y_test, pred), r2 = r2(y_test, pred), n_params = n_params)



# EDA 
print(summary(dat$y))
ggplot(dat, aes(y)) +
  geom_histogram(bins = 50, fill = "grey40", colour = "white") +
  labs(x = "Science score (PV1)", y = "Students") +
  theme_minimal()
ggsave("figures/outcome_hist.png", width = 6, height = 4, dpi = 300)



# OLS regression (baseline)
ols <- lm(y ~ ., data = train[, c("y", preds)])
ols_pred <- predict(ols, newdata = test)
cat("OLS train R2:", summary(ols)$r.squared, "\n")
if (any(is.na(coef(ols)))) warning("NA OLS coefficients (collinearity): ",
                                   paste(names(coef(ols))[is.na(coef(ols))], collapse = ", "))



# Ridge , elastic net, and lasso regression with cross-validation to select lambda.
# CV folds are assigned by SCHOOL so students from one school never sit in both the fitting and validation folds.
K <- 10
sch <- unique(train$CNTSCHID)
fold_of_school <- setNames(sample(rep(1:K, length.out = length(sch))), sch)
foldid <- unname(fold_of_school[as.character(train$CNTSCHID)])

alphas <- c(ridge = 0, enet = 0.5, lasso = 1)
cv_fits <- lapply(alphas, function(a) cv.glmnet(X_train, y_train, alpha = a, foldid = foldid))

results <- list(add_result("OLS", ols_pred, sum(!is.na(coef(ols))) - 1))
for (nm in names(cv_fits)) {
  for (s in c("lambda.min", "lambda.1se")) {
    p  <- as.numeric(predict(cv_fits[[nm]], newx = X_test, s = s))
    nz <- sum(as.matrix(coef(cv_fits[[nm]], s = s))[-1, 1] != 0)
    results[[length(results) + 1]] <- add_result(paste(nm, s), p, nz)
  }
}

# Lasso figures
png("figures/lasso_cv.png", width = 1800, height = 1200, res = 300)
plot(cv_fits$lasso); dev.off()

png("figures/lasso_path.png", width = 1800, height = 1200, res = 300)
plot(cv_fits$lasso$glmnet.fit, xvar = "lambda", label = FALSE)
abline(v = log(cv_fits$lasso$lambda.1se), lty = 2)
dev.off()

# Variables kept by lasso at lambda.1se
cf <- as.matrix(coef(cv_fits$lasso, s = "lambda.1se"))
sel <- data.frame(variable = rownames(cf), coef = cf[, 1]) |>
  filter(variable != "(Intercept)", coef != 0) |>
  arrange(desc(abs(coef)))
print(sel)

sel$type <- ifelse(sel$variable %in% dummy_names, "0/1 dummy", "Scale (per 1 SD)")

sel$variable <- factor(sel$variable, levels = sel$variable[order(abs(sel$coef))])

ggplot(sel, aes(coef, variable)) +
  geom_col(fill = "grey40") +
  facet_grid(type ~ ., scales = "free_y", space = "free_y") +
  labs(x = "Lasso coefficient (lambda.1se)", y = NULL) +
  theme_minimal()
ggsave("figures/lasso_coefs.png", width = 7, height = 8, dpi = 300)
sel$variable <- as.character(sel$variable)

# bayesian regression with horseshoe prior (via rstanarm)

if (RUN_BAYES) {
  cache <- "bayes_fit.rds"
  bfit <- NULL
  if (file.exists(cache)) {
    obj <- readRDS(cache)
    if (is.list(obj) && identical(obj$preds, preds)) bfit <- obj$fit
  }
  if (is.null(bfit)) {
    cat("Fitting Bayesian model (this takes a while)...\n")
    bfit <- stan_glm(y ~ ., data = train[, c("y", preds)], family = gaussian(),
                     prior = hs(), adapt_delta = 0.99,
                     chains = 4, iter = 1500, cores = 4, seed = 42)
    saveRDS(list(fit = bfit, preds = preds), cache)
  }
  
  draws <- as.matrix(bfit)
  stopifnot(all(preds %in% colnames(draws)))
  draws <- draws[, preds, drop = FALSE]
  
  post <- data.frame(
    variable = preds,
    median = apply(draws, 2, median),
    lo = apply(draws, 2, quantile, 0.025),
    hi = apply(draws, 2, quantile, 0.975)
  )
  post$excludes_zero <- post$lo > 0 | post$hi < 0
  post$lasso_kept <- post$variable %in% sel$variable
  print(table(lasso_kept = post$lasso_kept, bayes_excludes_zero = post$excludes_zero))
  cat("Variables where lasso and Bayes disagree:\n")
  print(post[post$lasso_kept != post$excludes_zero, ])
  write.csv(post, "figures/bayes_coefs.csv", row.names = FALSE)
  
  ggplot(post, aes(median, reorder(variable, abs(median)), colour = lasso_kept)) +
    geom_pointrange(aes(xmin = lo, xmax = hi), size = 0.3) +
    geom_vline(xintercept = 0, linetype = 2) +
    labs(x = "Posterior median and 95% interval", y = NULL, colour = "Kept by lasso") +
    theme_minimal()
  ggsave("figures/bayes_coefs.png", width = 7, height = 8, dpi = 300)
  
  top20 <- head(post[order(-abs(post$median)), ], 20)
  ggplot(top20, aes(median, reorder(variable, abs(median)), colour = lasso_kept)) +
    geom_pointrange(aes(xmin = lo, xmax = hi), size = 0.3) +
    geom_vline(xintercept = 0, linetype = 2) +
    labs(x = "Posterior median and 95% interval", y = NULL, colour = "Kept by lasso") +
    theme_minimal()
  ggsave("figures/bayes_coefs_top20.png", width = 6, height = 4.5, dpi = 300)
  
  # posterior predictive check
  pp_check(bfit, plotfun = "dens_overlay", nreps = 30) + theme_minimal()
  ggsave("figures/bayes_ppc.png", width = 6, height = 4, dpi = 300)
  
  # test predictions from posterior medians
  alpha <- coef(bfit)[["(Intercept)"]]
  bayes_pred <- as.numeric(alpha + X_test %*% post$median)
  results[[length(results) + 1]] <- add_result("Bayes horseshoe", bayes_pred, sum(post$excludes_zero))
}

# GAM regression with smooth terms for the key continuous predictors, linear terms for the rest.
# Fitted with k = 6 and k = 10 basis functions to check whether k = 6 was too restrictive.
smooth_vars <- intersect(c("escs", "science_efficacy", "JOYSCIE", "STBELSCIE", "ENVAWARE", "CURIO"), preds)
linear_vars <- setdiff(preds, smooth_vars)

fit_gam <- function(k) {
  f <- as.formula(paste("y ~", paste(c(sprintf("s(%s, k = %d)", smooth_vars, k), linear_vars),
                                     collapse = " + ")))
  bam(f, data = train, method = "fREML", discrete = TRUE)
}
gam_fits <- list(k6 = fit_gam(6), k10 = fit_gam(10))

for (nm in names(gam_fits)) {
  g <- gam_fits[[nm]]
  cat("\nGAM", nm, "| AIC:", AIC(g), "| total edf:", round(sum(g$edf), 1), "\n")
  results[[length(results) + 1]] <-
    add_result(paste("GAM", nm), as.numeric(predict(g, newdata = test)), round(sum(g$edf)) - 1)
}
cat("AIC OLS:", AIC(ols), "\n")

gam_fit <- gam_fits$k10
print(summary(gam_fit))   # edf near 1 = effectively linear; clearly above 1 = non-linear

png("figures/gam_check.png", width = 2400, height = 1800, res = 300)
par(mfrow = c(2, 2))
tryCatch(gam.check(gam_fit),
         error = function(e) message("gam.check failed: ", conditionMessage(e)))
dev.off()

png("figures/gam_smooths.png", width = 2400, height = 1600, res = 300)
plot(gam_fit, pages = 1, shade = TRUE, scale = 0)
dev.off()

gam_pred <- as.numeric(predict(gam_fits$k10, newdata = test))
ps <- data.frame(school = test$CNTSCHID,
                 ols = (y_test - ols_pred)^2, gam = (y_test - gam_pred)^2) |>
  group_by(school) |> summarise(ols = sum(ols), gam = sum(gam), n = n())
boot <- replicate(2000, { i <- sample(nrow(ps), replace = TRUE)
sqrt(sum(ps$ols[i]) / sum(ps$n[i])) - sqrt(sum(ps$gam[i]) / sum(ps$n[i])) })
quantile(boot, c(0.025, 0.5, 0.975))

# Final results table
results <- do.call(rbind, results)
results[, c("rmse", "r2")] <- round(results[, c("rmse", "r2")], 3)
print(results)
write.csv(results, "figures/part1_results.csv", row.names = FALSE)